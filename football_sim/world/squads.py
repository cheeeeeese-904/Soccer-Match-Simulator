"""Squad generation & roster conversion (world/squads.py).

Synthetic squads are generated when no roster data is supplied, and legacy
roster files (``ROSTERS`` / ``NBI_SQUADS`` tuples) are converted into full
attribute vectors here.  Every player gets a complete attribute vector plus a
small personality — nothing is a single number.

Realism improvements vs the simple generator:

* **Position-correlated injury_prone.**  Real injury data shows
  wingers and strikers are slightly more fragile than centre-backs
  (more sprints, more duels, more tackles taken).  The
  ``_INJURY_PRONE_BY_POSITION`` table is the source of truth;
  ``make_player`` reads it and shifts the per-player roll.

* **Fresh ``injury_memory = 0.0`` on every generated player**, so a
  squad from a previous-match carry-over doesn't get a phantom
  injury-memory bump.  Roster-loaded players also get the field
  explicitly zeroed.

* **Real-WorldDB squads get a small ``injury_prone`` jitter** so
  two clubs with the same rating don't end up with identical
  injury profiles.

* **Real-roster marker.**  Every player built from a real-roster
  row carries ``real_roster = True``.  This lets the
  :class:`WorldSim` audit how many named players are in the world
  (``world.real_player_count``), and lets the transfer market
  prefer real-roster names when patching a real-roster team.

* **Synthetic path is the explicit fallback.**  Players built from
  the synthetic generator carry ``real_roster = False`` and
  ``synthetic = True`` for an easy audit.  No silent mix-ups.

* **Per-roster-file format support** (``load_rosters_file``).  A
  user-provided ``roster_*.py`` is AST-parsed (never executed),
  the top-level ``ROSTERS`` dict is read, and each value list is
  converted into a real-roster team.  The new loader handles
  several real-world quirks: stray bare-name rows (``"Gabi
  Raikhy"`` instead of a 4-tuple) are coerced to default
  ``("Average", "CM", 65)`` rows; duplicate names within a team
  collapse to the highest-rated entry; tier labels
  (``"Good Striker"`` / ``"Defender"`` / ``"Average"``) become
  attribute boosts on the player.
"""

from __future__ import annotations

import ast as _ast
import re as _re
import unicodedata as _uni
import os
from typing import Dict, Iterable, List, Optional, Tuple

from football_sim.core.rng import RandomStream
from football_sim.players.player import Player, physique_for
from football_sim.players import attributes as A
from football_sim.teams.team import Team
from football_sim.teams.tactics import Tactic
from football_sim.world.manager import Manager

GENERIC_NAMES = (
    "Harry Kane", "Lionel Messi", "Cristiano Ronaldo", "Kylian Mbappe", "Neymar", "Kevin De Bruyne",
    "Mohamed Salah", "Robert Lewandowski", "Erling Haaland", "Virgil van Dijk", "Luka Modric", "Sadio Mane",
    "N'Golo Kante", "Alisson Becker", "Joshua Kimmich", "Son Heung-min", "Jamal Musiala", "Jude Bellingham",
    "Vinicius Junior", "Phil Foden", "Antoine Griezmann", "Karim Benzema", "Thibaut Courtois",
    "Gianluigi Donnarumma", "Marc-Andre ter Stegen", "Toni Kroos", "Bukayo Saka", "Frenkie de Jong", "Hakim Ziyech",
    "Andres Iniesta", "Emiliano Martinez", "Alexander Isak", "Victor Osimhen", "Florian Wirtz", "Pedri",
    "Dusan Vlahovic"
)

# Neutral filler names for squads that have no nationality pool of their own.
#
# ``GENERIC_NAMES`` above is a list of *real, identifiable* stars, so it must
# never be used to pad or fill an arbitrary squad: that is what used to hand
# Mohamed Salah to an Icelandic or Central Asian squad and put Messi, Ronaldo
# and Salah in every squad whose country had no pool.  Filler names below are
# invented, so a squad built from them can't be mistaken for a real player or
# imply the wrong nationality.
FILLER_NAMES = (
    "Aleksandr Orlov", "Bertil Nyholm", "Cem Yildiz", "Dario Fenn", "Emil Haugen",
    "Fabien Roux", "Gustav Lindqvist", "Henrik Dahl", "Ivan Kovacic Jr", "Jonas Ahlberg",
    "Kasper Moller", "Lars Bergstrom", "Matthias Egger", "Nikolai Sørensen", "Oskar Lehtinen",
    "Pavel Dvorak", "Quentin Mercier", "Rasmus Holbech", "Sander de Vries", "Tobias Rask",
    "Ulrik Søgaard", "Viktor Novák", "Wouter Jansen", "Yannick Bertrand", "Zsolt Varga",
    "Andrés Montoya", "Bruno Salvatierra", "Cristian Riquelme", "Diego Arenas", "Emilio Bustos",
    "Facundo Pivot", "Gonzalo Meza", "Hernán Dovetta", "Iván Sandoval", "Joaquín Peralta",
    "Leonardo Ferreyra", "Mateo Baeza", "Nicolás Cifuentes", "Octavio Riquelme", "Rodrigo Paz",
    "Sergio Alcaraz", "Tomás Iriarte", "Valentín Sosa", "Agustín Torreblanca", "Bautista Cruz",
    "Caleb Whitmore", "Dane Preston", "Elijah Braxton", "Garrett Holloway", "Hayden Kirkland",
    "Isaac Pemberton", "Jaxon Reddick", "Kellan Moss", "Logan Ashby", "Micah Tolliver",
    "Nolan Frye", "Owen Blackwell", "Reuben Calloway", "Spencer Vance", "Trent Marlow",
    "Abdul Rahman", "Adebola Fashola", "Bilal Cherif", "Chidi Nwosu", "Demba Sall",
    "Emeka Obi", "Femi Adebayo", "Ibrahim Sy", "Ismail Touré", "Koffi Mensah",
    "Lassana Diarra", "Mamadou Doumbia", "Nabil Hakim", "Oumar Sissoko", "Sami Khelifi",
    "Tariq Mansour", "Yassine Amrani", "Aarav Kapoor", "Bao Tran", "Chen Wei",
    "Daisuke Arai", "Farhan Iqbal", "Ganesh Pillai", "Hiroaki Sugimoto", "Jia Ming Chen",
    "Jun-ho Park", "Kiran Shah", "Minjun Seo", "Ravi Shankar", "Sang-ho Choi",
    "Takeshi Mori", "Yasmin Rahman", "Arun Boonmee", "Bambang Suryadi", "Chalermsak Sriboon",
    "Dedi Kurniawan", "Joko Susilo", "Nattapong Chaimongkol", "Suriyachai Wong", "Anh Nguyen",
    "Bao Chau", "Minh Trong", "Ngoc Anh", "Tuan Kiet", "Aarav Singha", "Dinesh Chandran",
    "Ishan Pillay", "Nuwan Fernando", "Ravindra Perera", "Sanjay Gupta", "Thilina Rajapaksa",
    "Alessio Berto", "Bruno Sarti", "Cesare Venturi", "Davide Rizzo", "Emanuele Costa",
    "Fabio Longo", "Giulio Ferraro", "Lorenzo Bassi", "Matteo Riva", "Niccolo Grassi",
)


NAME_POOLS: Dict[str, Tuple[str, ...]] = {
    "brazil": ("Alisson Becker", "Ederson Moraes", "Marquinhos", "Thiago Silva", "Eder Militao", "Casemiro",
               "Bruno Guimaraes", "Lucas Paqueta", "Rodrygo Goes", "Vinicius Junior", "Neymar", "Richarlison",
               "Gabriel Jesus", "Gabriel Martinelli", "Raphinha", "Antony", "Roberto Firmino", "Fabinho",
               "Douglas Luiz", "Endrick", "Matheus Cunha", "Gerson", "Everton Ribeiro", "Pedro", "Wendell", "Danilo",
               "Rafael Veiga", "Bruno Cortez", "Lucas Moura"),
    "argentina": ("Emiliano Martinez", "Lionel Messi", "Lautaro Martinez", "Julian Alvarez", "Enzo Fernandez",
                  "Alexis Mac Allister", "Rodrigo De Paul", "Cristian Romero", "Nahuel Molina", "Nicolas Otamendi",
                  "Lisandro Martinez", "Giovani Lo Celso", "Angel Di Maria", "Paulo Dybala", "Alejandro Garnacho",
                  "Marcos Acuna", "Nicolas Tagliafico", "Exequiel Palacios", "Leandro Paredes", "Guido Rodriguez",
                  "Geronimo Rulli", "Juan Foyth", "German Pezzella", "Nicolas Gonzalez", "Thiago Almada",
                  "Emiliano Buendia", "Facundo Buonanotte", "Facundo Medina", "Nehuen Perez"),
    "mexico": ("Guillermo Ochoa", "Edson Alvarez", "Hirving Lozano", "Raul Jimenez", "Santiago Gimenez",
               "Luis Chavez", "Cesar Montes", "Johan Vasquez", "Jorge Sanchez", "Orbelin Pineda", "Carlos Rodriguez",
               "Uriel Antuna", "Jesus Gallardo", "Kevin Alvarez", "Israel Reyes", "Luis Romo", "Roberto Alvarado",
               "Henry Martin", "Alexis Vega", "Andres Guardado", "Hector Herrera", "Julian Quinones", "Nestor Araujo",
               "Gilberto Sepulveda", "Erick Gutierrez", "Rogelio Funes Mori", "Javier Hernandez", "Efrain Alvarez"),
    "colombia": ("David Ospina", "James Rodriguez", "Luis Diaz", "Juan Cuadrado", "Davinson Sanchez", "Yerry Mina",
                 "Rafael Santos Borre", "Jhon Cordoba", "Miguel Borja", "Luis Sinisterra", "Jhon Arias",
                 "Mateus Uribe", "Wilmar Barrios", "Richard Rios", "Daniel Munoz", "Johan Mojica", "Camilo Vargas",
                 "Santiago Arias", "Oscar Murillo", "Jefferson Lerma", "Kevin Castano", "Jorge Carrascal",
                 "Yaser Asprilla", "Duvan Zapata", "Juan Fernando Quintero", "Dairon Asprilla", "Jackson Martinez",
                 "Teofilo Gutierrez"),
    "chile": ("Claudio Bravo", "Alexis Sanchez", "Arturo Vidal", "Eduardo Vargas", "Ben Brereton", "Gary Medel",
              "Charles Aranguiz", "Mauricio Isla", "Enzo Roco", "Guillermo Maripan", "Paulo Diaz", "Eugenio Mena",
              "Nicolas Castillo", "Diego Valdes", "Marcelino Nunez", "Matias Catalan", "Gabriel Arias",
              "Rodrigo Echeverria", "Esteban Pavez", "Jean Meneses", "Alexander Aravena", "Victor Davila",
              "Lorenzo Reyes", "Gary Tello", "Jean Beausejour", "Matias Fernandez", "Pablo Solari", "Carlos Palacios"),
    "peru": ("Paolo Guerrero", "Pedro Gallese", "Renato Tapia", "Yoshimar Yotun", "Andre Carrillo", "Edison Flores",
             "Christian Cueva", "Gianluca Lapadula", "Miguel Trauco", "Christofer Gonzales", "Sergio Pena",
             "Luis Advincula", "Aldo Corzo", "Miguel Araujo", "Carlos Zambrano", "Wilder Cartagena", "Piero Quispe",
             "Bryan Reyna", "Joao Grimaldo", "Pedro Aquino", "Alexander Callens", "Gianfranco Espejo",
             "Jostin Alzamora", "Angelo Campos", "Luis Abram", "Claudio Pizarro", "Jefferson Farfan"),
    "germany": ("Manuel Neuer", "Marc-Andre ter Stegen", "Antonio Rudiger", "Mats Hummels", "Joshua Kimmich",
                "Leon Goretzka", "Ilkay Gundogan", "Toni Kroos", "Jamal Musiala", "Florian Wirtz", "Leroy Sane",
                "Serge Gnabry", "Kai Havertz", "Niklas Fullkrug", "Thomas Muller", "Timo Werner", "Julian Brandt",
                "David Raum", "Niklas Sule", "Jonathan Tah", "Robin Koch", "Jonas Hofmann", "Robert Andrich",
                "Pascal Gross", "Bastian Schweinsteiger", "Mesut Ozil", "Mario Gotze"),
    "italy": ("Gianluigi Donnarumma", "Leonardo Bonucci", "Giorgio Chiellini", "Nicolo Barella", "Jorginho",
              "Marco Verratti", "Lorenzo Pellegrini", "Federico Chiesa", "Giacomo Raspadori", "Ciro Immobile",
              "Gianluca Mancini", "Giovanni Di Lorenzo", "Federico Dimarco", "Sandro Tonali", "Manuel Locatelli",
              "Bryan Cristante", "Alessandro Bastoni", "Francesco Acerbi", "Matteo Darmian", "Davide Frattesi",
              "Gianluigi Buffon", "Domenico Berardi", "Matteo Politano", "Nicolo Zaniolo", "Mateo Retegui",
              "Wilfried Gnonto"),
    "spain": ("Sergio Ramos", "Sergio Busquets", "Andres Iniesta", "David Villa", "Xavi Hernandez", "Iker Casillas",
              "Alvaro Morata", "Rodri", "Pedri", "Gavi", "Mikel Oyarzabal", "Dani Olmo", "Ferran Torres",
              "Nico Williams", "Lamine Yamal", "Unai Simon", "Aymeric Laporte", "Pau Torres", "Dani Carvajal",
              "Jordi Alba", "Marco Asensio", "Mikel Merino", "Fabian Ruiz", "Jesus Navas", "Joselu", "Isco Alarcon"),
    "france": ("Hugo Lloris", "Kylian Mbappe", "Antoine Griezmann", "N'Golo Kante", "Raphael Varane",
               "Theo Hernandez", "Lucas Hernandez", "Olivier Giroud", "Ousmane Dembele", "Kingsley Coman",
               "Adrien Rabiot", "Aurelien Tchouameni", "Eduardo Camavinga", "Jules Kounde", "Dayot Upamecano",
               "Ibrahima Konate", "William Saliba", "Mike Maignan", "Benjamin Pavard", "Jean-Philippe Mateta",
               "Marcus Thuram", "Randal Kolo Muani", "Christopher Nkunku", "Bradley Barcola", "Thierry Henry",
               "Zinedine Zidane", "Patrick Vieira", "Lilian Thuram"),
    "england": ("Harry Kane", "Bukayo Saka", "Phil Foden", "Jude Bellingham", "Declan Rice", "Harry Maguire",
                "Jordan Pickford", "Kyle Walker", "John Stones", "Trent Alexander-Arnold", "Raheem Sterling",
                "Jack Grealish", "Marcus Rashford", "James Maddison", "Mason Mount", "Jordan Henderson",
                "Reece James", "Luke Shaw", "Ben Chilwell", "Kalvin Phillips", "Ollie Watkins", "Ivan Toney",
                "Conor Gallagher", "Marc Guehi", "Eberechi Eze", "Cole Palmer"),
    "portugal": ("Cristiano Ronaldo", "Bruno Fernandes", "Bernardo Silva", "Joao Cancelo", "Ruben Dias", "Diogo Jota",
                 "Rafael Leao", "Joao Felix", "Nuno Mendes", "Ruben Neves", "Danilo Pereira", "Pepe", "Rui Patricio",
                 "Diogo Costa", "Joao Palhinha", "Vitinha", "Otavio", "Goncalo Ramos", "Pedro Neto", "Nelson Semedo",
                 "Antonio Silva", "Matheus Nunes", "Francisco Conceicao", "Ricardo Horta", "Eusebio", "Rui Costa",
                 "Nani", "Paulo Futre"),
    "netherlands": ("Virgil van Dijk", "Frenkie de Jong", "Memphis Depay", "Cody Gakpo", "Matthijs de Ligt",
                    "Donyell Malen", "Xavi Simons", "Daley Blind", "Denzel Dumfries", "Nathan Ake", "Stefan de Vrij",
                    "Georginio Wijnaldum", "Ryan Gravenberch", "Justin Bijlow", "Andries Noppert", "Jurrien Timber",
                    "Tijjani Reijnders", "Marten de Roon", "Steven Bergwijn", "Wout Weghorst", "Teun Koopmeiners",
                    "Jeremie Frimpong", "Bart Verbruggen", "Joey Veerman", "Robin van Persie", "Arjen Robben",
                    "Wesley Sneijder", "Dennis Bergkamp"),
    "belgium": ("Kevin De Bruyne", "Romelu Lukaku", "Thibaut Courtois", "Jan Vertonghen", "Toby Alderweireld",
                "Youri Tielemans", "Leandro Trossard", "Jeremy Doku", "Axel Witsel", "Dries Mertens", "Eden Hazard",
                "Michy Batshuayi", "Amadou Onana", "Timothy Castagne", "Thomas Meunier", "Wout Faes", "Arthur Theate",
                "Charles De Ketelaere", "Lois Openda", "Orel Mangala", "Yannick Carrasco", "Dodi Lukebakio",
                "Matz Sels", "Koen Casteels", "Jean-Marie Pfaff", "Jan Ceulemans", "Enzo Scifo", "Luc Nilis"),
    "turkey": ("Hakan Calhanoglu", "Arda Guler", "Cengiz Under", "Merih Demiral", "Kaan Ayhan", "Ugurcan Cakir",
               "Caglar Soyuncu", "Zeki Celik", "Salih Ozcan", "Orkun Kokcu", "Kenan Yildiz", "Burak Yilmaz",
               "Altay Bayindir", "Yusuf Yazici", "Ferdi Kadioglu", "Kerem Akturkoglu", "Irfan Can Kahveci",
               "Ozan Kabak", "Emre Akbaba", "Ahmet Kutucu", "Emre Can", "Omer Bayram", "Riza Durmisi", "Serdar Aziz",
               "Mert Gunok", "Berat Ozdemir", "Halil Dervisoglu", "Taylan Antalyali"),
    "greece": ("Kostas Tsimikas", "Odisseas Vlachodimos", "Anastasios Bakasetas", "Georgios Tzavellas",
               "Petros Mantalos", "Christos Tzolis", "Giorgos Masouras", "Vangelis Pavlidis", "Fotis Ioannidis",
               "Dimitrios Pelkas", "Georgios Savvidis", "Andreas Bouchalakis", "Dimitris Pelekoudas",
               "Konstantinos Mavropanos", "Pantelis Chatzidiakos", "Stefanos Athanasiadis", "Georgios Giakoumakis",
               "Lazaros Rota", "Dimitris Kourbelis", "Taxiarchis Fountas", "Marios Oikonomou",
               "Sokratis Papastathopoulos", "Kostas Manolas", "Theofanis Gekas", "Giorgos Karagounis",
               "Angelos Charisteas", "Traianos Dellas", "Sotiris Ninis"),
    "poland": ("Robert Lewandowski", "Wojciech Szczesny", "Piotr Zielinski", "Kamil Glik", "Jan Bednarek",
               "Jakub Kiwior", "Przemyslaw Frankowski", "Nicola Zalewski", "Matty Cash", "Arkadiusz Milik",
               "Krzysztof Piatek", "Karol Swiderski", "Sebastian Szymanski", "Jakub Piotrowski",
               "Bartosz Bereszynski", "Lukasz Skorupski", "Szymon Zurkowski", "Dawid Kownacki", "Karol Linetty",
               "Tymoteusz Puchacz", "Zbigniew Boniek", "Grzegorz Lato", "Euzebiusz Smolarek", "Jakub Blaszczykowski",
               "Lukasz Piszczek", "Kamil Grosicki", "Arkadiusz Reca", "Lukasz Fabianski"),
    "romania": ("Radu Dragusin", "Nicolae Stanciu", "Florin Nita", "Andrei Burca", "Ianis Hagi", "Dennis Man",
                "Razvan Marin", "Alexandru Mitrita", "Florin Tanase", "George Puscas", "Valentin Mihaila",
                "Darius Olaru", "Andrei Ratiu", "Horatiu Moldovan", "Nicusor Bancu", "Alexandru Cicaldau",
                "Mihai Dobre", "Octavian Popescu", "Cristian Manea", "Adrian Rus", "Gheorghe Hagi", "Adrian Mutu",
                "Dan Petrescu", "Cosmin Contra", "Adrian Ilie", "Ciprian Marica", "Vlad Chiriches", "Florin Andone"),
    "serbia": ("Dusan Vlahovic", "Sergej Milinkovic-Savic", "Dusan Tadic", "Aleksandar Mitrovic", "Filip Kostic",
               "Predrag Rajkovic", "Nikola Milenkovic", "Strahinja Pavlovic", "Milos Veljkovic", "Luka Jovic",
               "Andrija Zivkovic", "Nemanja Gudelj", "Sasa Lukic", "Vanja Milinkovic-Savic", "Filip Mladenovic",
               "Lazar Samardzic", "Ivan Ilic", "Dejan Kulusevski", "Milan Borjan", "Darko Lazovic",
               "Sinisa Mihajlovic", "Dejan Stankovic", "Nemanja Vidic", "Branislav Ivanovic", "Nemanja Matic",
               "Dejan Savicevic", "Vladimir Stojkovic", "Aleksandar Kolarov"),
    "croatia": ("Luka Modric", "Ivan Perisic", "Mateo Kovacic", "Marcelo Brozovic", "Josko Gvardiol",
                "Dominik Livakovic", "Andrej Kramaric", "Mario Pasalic", "Ante Budimir", "Mislav Orsic",
                "Lovro Majer", "Josip Sutalo", "Nikola Vlasic", "Borna Sosa", "Dejan Lovren", "Ivan Ivusic",
                "Petar Musa", "Kristijan Jakic", "Marko Livaja", "Luka Ivanusec", "Bruno Petkovic",
                "Dominik Kotarski", "Josip Stanisic", "Borna Barisic", "Davor Suker", "Zvonimir Boban",
                "Robert Prosinecki", "Alen Boksic"),
    "russia": ("Igor Akinfeev", "Aleksandr Golovin", "Mario Fernandes", "Artem Dzyuba", "Aleksei Miranchuk",
               "Anton Miranchuk", "Matvei Safonov", "Roman Zobnin", "Daler Kuzyaev", "Georgi Dzhikiya",
               "Viatcheslav Karavaev", "Dmitri Barinov", "Rifat Zhemaletdinov", "Fyodor Smolov", "Daniil Fomin",
               "Denis Makarov", "Denis Cheryshev", "Dmitri Kombarov", "Andrei Semyonov", "Fedor Chalov", "Lev Yashin",
               "Andrey Arshavin", "Yuri Zhirkov", "Alan Dzagoev", "Roman Pavlyuchenko", "Alexander Kerzhakov",
               "Dmitri Sychev", "Vladimir Beschastnykh"),
    "ukraine": ("Oleksandr Zinchenko", "Andriy Yarmolenko", "Mykhailo Mudryk", "Victor Tsygankov",
                "Ruslan Malinovskyi", "Artem Dovbyk", "Taras Stepanenko", "Mykola Matviyenko", "Ilya Zabarnyi",
                "Anatoliy Trubin", "Oleksandr Karavayev", "Vitaliy Mykolenko", "Roman Yaremchuk", "Mykola Shaparenko",
                "Oleksandr Zubkov", "Andriy Lunin", "Yukhym Konoplya", "Bohdan Mykhaylichenko", "Oleksandr Svatok",
                "Danylo Sikan", "Andriy Shevchenko", "Serhii Rebrov", "Oleg Blokhin", "Oleksandr Shovkovskyi",
                "Anatoliy Tymoshchuk", "Yevhen Konoplyanka", "Yaroslav Rakitskyi", "Viktor Kovalenko"),
    "sweden": ("Alexander Isak", "Emil Forsberg", "Victor Lindelof", "Dejan Kulusevski", "Robin Olsen",
               "Sebastian Larsson", "Anthony Elanga", "Viktor Gyokeres", "Mattias Svanberg", "Albin Ekdal",
               "Emil Krafth", "Ludwig Augustinsson", "Isak Hien", "Filip Helander", "Viktor Claesson",
               "Kristoffer Nordfeldt", "Jesper Karlstrom", "Marcus Rohden", "Jens Cajuste", "Robin Quaison",
               "Zlatan Ibrahimovic", "Henrik Larsson", "Freddie Ljungberg", "Olof Mellberg", "Andreas Isaksson",
               "Markus Rosenberg", "Sebastian Andersson"),
    "norway": ("Erling Haaland", "Martin Odegaard", "Alexander Sorloth", "Sander Berge", "Mohamed Elyounoussi",
               "Kristoffer Ajer", "Orjan Nyland", "Stefan Strandberg", "Fredrik Bjorkan", "Jorgen Strand Larsen",
               "Antonio Nusa", "Oscar Bobb", "Leo Ostigard", "Mats Moller Daehli", "Julian Ryerson",
               "Kristian Thorstvedt", "Marcus Pedersen", "Jens Petter Hauge", "Hakon Evjen", "Mathias Normann",
               "Ole Gunnar Solskjaer", "John Arne Riise", "Ronny Johnsen", "Morten Gamst Pedersen", "Tore Andre Flo",
               "Stale Solbakken", "Havard Nordtveit", "Joshua King"),
    "denmark": ("Christian Eriksen", "Kasper Schmeichel", "Rasmus Hojlund", "Pierre-Emile Hojbjerg",
                "Andreas Christensen", "Joachim Andersen", "Simon Kjaer", "Yussuf Poulsen", "Mikkel Damsgaard",
                "Jannik Vestergaard", "Joakim Maehle", "Rasmus Kristensen", "Frederik Ronnow", "Thomas Delaney",
                "Jonas Wind", "Andreas Skov Olsen", "Daniel Wass", "Jesper Lindstrom", "Victor Kristiansen",
                "Morten Hjulmand", "Peter Schmeichel", "Michael Laudrup", "Brian Laudrup", "Allan Simonsen",
                "Daniel Agger", "William Kvist", "Jesper Gronkjaer", "Morten Olsen"),
    "finland": ("Teemu Pukki", "Lukas Hradecky", "Robin Lod", "Joel Pohjanpalo", "Glen Kamara", "Robert Ivanov",
                "Jere Uronen", "Nikolai Alho", "Leo Vaisanen", "Fredrik Jensen", "Rasmus Schuller",
                "Benjamin Kallman", "Joona Toivio", "Albin Granlund", "Kaan Kairinen", "Urho Nissila", "Pyry Soiri",
                "Daniel O'Shaughnessy", "Nillo Maenpaa", "Ilmari Niskanen", "Onni Valakari", "Naatan Skytta",
                "Anssi Suhonen", "Oliver Antman", "Rasmus Karjalainen", "Jesse Joronen", "Arttu Hoskonen",
                "Mikael Soisalo"),
    "austria": ("David Alaba", "Marcel Sabitzer", "Christoph Baumgartner", "Marko Arnautovic", "Konrad Laimer",
                "Xaver Schlager", "Alexander Schlager", "Nicolas Seiwald", "Stefan Lainer", "Kevin Danso",
                "Phillip Lienhart", "Patrick Wimmer", "Michael Gregoritsch", "Aleksandar Dragovic",
                "Florian Grillitsch", "Andreas Ulmer", "Maximilian Arnold", "Gernot Trauner", "Heinz Lindner",
                "Romano Schmid", "Andreas Kuen", "Nikola Bockaj", "Manfred Fischer", "Hans Krankl", "Andreas Herzog",
                "Toni Polster", "Paul Scharner", "Stefan Ilsanker"),
    "switzerland": ("Granit Xhaka", "Yann Sommer", "Xherdan Shaqiri", "Manuel Akanji", "Breel Embolo",
                    "Denis Zakaria", "Nico Elvedi", "Ruben Vargas", "Fabian Schar", "Dan Ndoye", "Remo Freuler",
                    "Gregor Kobel", "Ricardo Rodriguez", "Noah Okafor", "Zeki Amdouni", "Silvan Widmer",
                    "Djibril Sow", "Fabian Rieder", "Michel Aebischer", "Eray Comert", "Alexander Frei",
                    "Ciriaco Sforza", "Hakan Yakin", "Philippe Senderos", "Valon Behrami", "Blerim Dzemaili",
                    "Steve von Bergen", "Stephane Chapuisat"),
    "hungary": ("Dominik Szoboszlai", "Peter Gulacsi", "Willi Orban", "Attila Szalai", "Roland Sallai", "Adam Nagy",
                "Denes Dibusz", "Adam Szalai", "Laszlo Kleinheisler", "Balint Vecsei", "Bendeguz Bolla",
                "Zsolt Kalmar", "Andras Schafer", "Kevin Csoboth", "Barnabas Varga", "Martin Adam", "Milos Kerkez",
                "Callum Styles", "Botond Balogh", "Endre Botka", "Attila Fiola", "Daniel Gazdag", "Ferenc Puskas",
                "Sandor Kocsis", "Zoltan Gera", "Tamas Hajnal", "Jozsef Bozsik", "Robert Feczesin"),
    "czech_republic": ("Patrik Schick", "Tomas Soucek", "Vladimir Coufal", "Jakub Brabec", "Adam Hlozek",
                       "Tomas Holec", "Alex Kral", "Pavel Bucha", "Adam Karabec", "Michal Sadilek", "Ondrej Kudela",
                       "Filip Novak", "Jindrich Stanek", "Tomas Kovar", "Vaclav Jurecka", "Jan Boril",
                       "Lubor Selnicka", "Matej Kolar", "Stepan Chaloupek", "Ondrej Lingr", "Petr Cech",
                       "Tomas Rosicky", "Pavel Nedved", "Karel Poborsky", "Vladimir Smicer", "Tomas Galasek",
                       "Milan Baros", "Jan Koller"),
    "slovakia": ("Milan Skriniar", "Martin Dubravka", "Marek Hamsik", "Ondrej Duda", "Stanislav Lobotka",
                 "Juraj Kucka", "Peter Pekarik", "Denis Vavro", "Robert Bozenik", "Lukas Haraslin", "Matus Bero",
                 "Ivan Schranz", "Lubo Obert", "Patrik Hrosovsky", "Adam Ruzek", "Tomas Surgala", "Martin Dvorak",
                 "Marek Sapara", "Filip Suslov", "Matej Olah", "Marek Mintal", "Robert Vittek", "Stanislav Sestak",
                 "Kornel Salata", "Tomas Hubocan", "Norbert Gyomber", "Martin Skrtel", "Jan Durica"),
    "bulgaria": ("Kiril Despodov", "Georgi Ivanov", "Todor Nedelev", "Ivelin Popov", "Anton Nedyalkov",
                 "Dimitar Iliev", "Petar Zanev", "Bozhidar Kraev", "Daniel Naumov", "Vasil Bozhikov",
                 "Nikolay Mihaylov", "Ilia Gruev", "Dominik Yankov", "Radoslav Kirilov", "Valentin Antov",
                 "Kristiyan Malinov", "Georgi Kostadinov", "Svetoslav Kovachev", "Aleksandar Kolev",
                 "Krasimir Grigorov", "Hristo Stoichkov", "Dimitar Berbatov", "Stiliyan Petrov", "Martin Petrov",
                 "Emil Kostadinov", "Krasimir Balakov", "Georgi Asparuhov", "Lubo Penev"),
    "ireland": ("Evan Ferguson", "Seamus Coleman", "Matt Doherty", "Shane Duffy", "Nathan Collins", "Gavin Bazunu",
                "Josh Cullen", "Callum Robinson", "Jason Knight", "Caoimhin Kelleher", "John Egan", "Aaron Connolly",
                "Jeff Hendrick", "Enda Stevens", "Adam Idah", "Michael Obafemi", "Chiedozie Ogbene", "Will Smallbone",
                "James McClean", "Alan Browne", "Dara O'Shea", "Mark Travers", "Ryan Manning", "Troy Parrott",
                "Roy Keane", "Shay Given", "Damien Duff", "John O'Shea"),
    "iceland": ("Hannes Halldorsson", "Gylfi Sigurdsson", "Birkir Bjarnason", "Alfred Finnbogason",
                "Ragnar Sigurdsson", "Johann Gudmundsson", "Aron Gunnarsson", "Kolbeinn Sigthorsson",
                "Sverrir Ingason", "Hordur Magnusson", "Birkir Saevarsson", "Jon Fjoluson", "Aron Einar Gunnarsson",
                "Runar Runarsson", "Kari Arnason", "Stefan Thordarson", "Andri Gudjohnsen", "Albert Gudmundsson",
                "Hakon Arnar Haraldsson", "Isak Johannesson", "Eidur Gudjohnsen", "Hermann Hreidarsson",
                "Heidar Helguson", "Jon Dadi Bodvarsson"),
    "egypt": ("Mohamed Salah", "Mohamed Elneny", "Omar Marmoush", "Mostafa Mohamed", "Mahmoud Trezeguet",
              "Ahmed Hegazi", "Mohamed El Shenawy", "Emam Ashour", "Marwan Attia", "Ahmed Fatouh", "Ali Gabr",
              "Karim Hafez", "Hassan Youssef", "Mahmoud Hassan", "Ahmed Sayed Zizo", "Mahmoud Saber", "Tarek Hamed",
              "Amr El Solia", "Omar Gaber", "Ahmed El Sheikh", "Mohamed Aboutrika", "Ahmed Hassan", "Essam El-Hadary",
              "Hossam Hassan", "Mahmoud Al-Khatib", "Shikabala", "Amr Zaki", "Nader El-Sayed"),
    "nigeria": ("Victor Osimhen", "Wilfred Ndidi", "Alex Iwobi", "Samuel Chukwueze", "Kelechi Iheanacho",
                "Moses Simon", "Ademola Lookman", "Joe Aribo", "Calvin Bassey", "Semi Ajayi", "Ola Aina",
                "Frank Onyeka", "Terem Moffi", "Taiwo Awoniyi", "Umar Sadiq", "Bright Osayi-Samuel",
                "William Troost-Ekong", "Ahmed Musa", "Cyriel Dessers", "Peter Olayinka", "Oghenekaro Etebo",
                "Tyronne Ebuehi", "Nwankwo Kanu", "Jay-Jay Okocha", "Rashidi Yekini", "Sunday Oliseh",
                "Yakubu Aiyegbeni", "Peter Odemwingie"),
    "morocco": ("Yassine Bounou", "Hakim Ziyech", "Achraf Hakimi", "Youssef En-Nesyri", "Noussair Mazraoui",
                "Sofyan Amrabat", "Azzedine Ounahi", "Romain Saiss", "Nayef Aguerd", "Bilal El Khannous",
                "Yahya Attiat-Allah", "Amine Harit", "Oussama El Azzouzi", "Ilias Chair", "Abde Ezzalzouli",
                "Ayoub El Kaabi", "Zakaria Aboukhlal", "Munir El Haddadi", "Targhalline Azzedine", "Reda Tagnaouti",
                "Mustapha Hadji", "Noureddine Naybet", "Marouane Chamakh", "Medhi Benatia", "Mbark Boussoufa",
                "Youssef Safri", "Badr El Kaddouri", "Adil Ramzi"),
    "algeria": ("Riyad Mahrez", "Ismael Bennacer", "Yacine Brahimi", "Islam Slimani", "Ramiz Zerrouki",
                "Houssem Aouar", "Andy Delort", "Youcef Belaili", "Aissa Mandi", "Ramy Bensebaini", "Mohamed Amoura",
                "Adem Zorgane", "Rayan Ait-Nouri", "Nabil Bentaleb", "Yacine Farsi", "Anthony Mandrea",
                "Baghdad Bounedjah", "Said Benrahma", "Farès Chaibi", "Sofiane Feghouli", "Riyad Boudebouz",
                "Adlene Guedioura", "Medhi Lacen", "Mustapha Dahleb", "Ali Benarbia"),
    "tunisia": ("Wahbi Khazri", "Youssef Msakni", "Ellyes Skhiri", "Aissa Laidouni", "Montassar Talbi", "Dylan Bronn",
                "Seifeddine Jaziri", "Naïm Sliti", "Aymen Dahmen", "Ferjani Sassi", "Hamza Mathlouthi",
                "Anis Ben Slimane", "Mohamed Ali Ben Romdhane", "Hannibal Mejbri", "Beji Fall", "Ali Abdi",
                "Oussama Haddadi", "Taha Yassine Khenissi", "Firas Ben Larbi", "Khalil Hessine", "Radhi Jaidi",
                "Francileudo Santos", "Hatem Trabelsi", "Selim Benachour", "Issam Jemaa", "Aymen Abdennour",
                "Adel Chedli", "Haikel Guemamdia"),
    "senegal": ("Sadio Mane", "Edouard Mendy", "Kalidou Koulibaly", "Idrissa Gana Gueye", "Ismaila Sarr",
                "Nicolas Jackson", "Cheikhou Kouyate", "Boulaye Dia", "Pape Matar Sarr", "Iliman Ndiaye",
                "Mamadou Loum", "Habib Diallo", "Moussa Niakhate", "Abdou Diallo", "Youssouf Sabaly", "Alfred Gomis",
                "Krepin Diatta", "Pape Habib Sarr", "Bamba Dieng", "Lamine Camara", "El Hadji Diouf", "Henri Camara",
                "Khalilou Fadiga", "Aliou Cisse", "Salif Diao", "Pape Bouba Diop", "Moussa Sow", "Ferdinand Coly"),
    "cameroon": ("Samuel Eto'o", "Vincent Aboubakar", "Andre Onana", "Eric Choupo-Moting", "Karl Toko Ekambi",
                 "Andre-Frank Zambo Anguissa", "Nouhou Tolo", "Nicolas Nkoulou", "Jean-Charles Castelletto",
                 "Collins Fai", "Bryan Mbeumo", "Martin Hongla", "Pierre Kunde", "Olivier Ntcham", "Moumi Ngamaleu",
                 "Georges-Kevin Nkoudou", "Clinton Njie", "Carlos Kameni", "Jerome Onguene", "Fabrice Ondoa",
                 "Roger Milla", "Rigobert Song", "Patrick M'Boma", "Thomas N'Kono", "Geremi Njitap",
                 "Francois Omam-Biyik", "Pierre Wome", "Marc-Vivien Foe"),
    "ghana": ("Mohammed Kudus", "Thomas Partey", "Andre Ayew", "Jordan Ayew", "Daniel Amartey", "Alexander Djiku",
              "Iñaki Williams", "Antoine Semenyo", "Mohammed Salisu", "Salis Abdul Samed", "Tariq Lamptey",
              "Kamaldeen Sulemana", "Joseph Paintsil", "Ernest Nuamah", "Kingsley Schindler", "Ransford Yeboah",
              "Gideon Mensah", "Alidu Seidu", "Lawrence Ati-Zigi", "Osman Bukari", "Ebenezer Annan", "Patrick Kpozo",
              "Kofi Kyereh", "Abedi Pele", "Michael Essien", "Tony Yeboah", "Stephen Appiah", "Sulley Muntari"),
    "ivory_coast": ("Sebastien Haller", "Franck Kessie", "Nicolas Pepe", "Yaya Toure", "Didier Drogba",
                    "Serge Aurier", "Willy Boly", "Ibrahim Sangare", "Maxwel Cornet", "Eric Bailly", "Seko Fofana",
                    "Simon Adingra", "Odilon Kossounou", "Evan Ndicka", "Hamed Traore", "Jean Michael Seri",
                    "Ghislain Konan", "Kouadio Kone", "Christian Kouame", "Mohamed Diaby", "Salomon Kalou",
                    "Gervinho", "Emmanuel Eboue", "Didier Zokora", "Wilfried Bony", "Max Gradel", "Jean Koudou",
                    "Cheick Diabate"),
    "south_africa": ("Percy Tau", "Ronwen Williams", "Bongani Zungu", "Themba Zwane", "Lyle Foster", "Teboho Mokoena",
                     "Siyanda Xulu", "Grant Kekana", "Keagan Dolly", "Thapelo Morena", "Mothobi Mvala",
                     "Kermit Erasmus", "Thulani Serero", "Itumeleng Khune", "Bradley Grobler", "Evidence Makgopa",
                     "Kgaogelo Sekgota", "Kamohelo Mokotjo", "Aubrey Modiba", "Dean Furman", "Benni McCarthy",
                     "Siphiwe Tshabalala", "Steven Pienaar", "Lucas Radebe", "Mark Fish", "Katlego Mphela",
                     "Delron Buckley", "Anele Ngcongca"),
    "kenya": ("Victor Wanyama", "Michael Olunga", "Brian Mandela", "Joseph Okumu", "Patrick Matasi", "Ayub Masika",
              "Timothy Otieno", "Alphonce Omija", "Jockins Atudo", "Eric Ouma", "Clifton Miheso", "John Avire",
              "Peter Mohammed", "Daniel Anyembe", "Moses Wanjala", "Vincent Oburu", "Graham Otieno", "Marx Origi",
              "Boniface Oluoch", "Sammy Onyango", "McDonald Mariga", "Dennis Oliech", "Erick Kapaito",
              "Cliff Nyakeya", "Derrick Otim", "Dennis Odhiambo"),
    "japan": ("Takefusa Kubo", "Wataru Endo", "Kaoru Mitoma", "Takumi Minamino", "Takehiro Tomiyasu",
              "Hidemasa Morita", "Daichi Kamada", "Junya Ito", "Ko Itakura", "Shogo Taniguchi", "Ritsu Doan",
              "Ao Tanaka", "Yuto Nagatomo", "Zion Suzuki", "Daizen Maeda", "Ayase Ueda", "Kyogo Furuhashi",
              "Keito Nakamura", "Koki Machida", "Hiroki Ito", "Yukinari Sugawara", "Gaku Shibasaki", "Maya Yoshida",
              "Takuma Asano", "Shinji Kagawa", "Keisuke Honda", "Shinji Okazaki", "Makoto Hasebe"),
    "south_korea": ("Son Heung-min", "Kim Min-jae", "Lee Kang-in", "Hwang Hee-chan", "Hwang In-beom", "Cho Gue-sung",
                    "Lee Jae-sung", "Jung Woo-young", "Kim Seung-gyu", "Kim Young-gwon", "Kim Jin-su", "Hwang Ui-jo",
                    "Lee Ki-je", "Kim Moon-hwan", "Oh Hyeon-gyu", "Paik Seung-ho", "Yang Hyun-jun", "Park Jin-seop",
                    "Moon Seon-min", "Jo Hyeon-woo", "Song Bum-keun", "Kim Ji-su", "Jeong Woo-yeong",
                    "Kim Seung-beom", "Park Ji-sung", "Cha Bum-kun", "Ki Sung-yueng", "Lee Chung-yong"),
    "china": ("Wu Lei", "Zhang Linpeng", "Yan Junling", "Wang Dalei", "Jiang Guangtai", "Zhu Chenjie", "Wu ShaoCong",
              "Xu Xin", "Li Ke", "Zhang Xizhe", "Wei Shihao", "Tan Long", "Hao Junmin", "Gao Junyi", "Liu Yang",
              "Liu Binbin", "Li Ang", "Chen Pu", "Yao Junsheng", "He Guan", "Deng Hanwen", "Xie Pengfei", "Fang Hao",
              "Liu Jiansuo", "Sun Jihai", "Fan Zhiyi", "Zheng Zhi", "Li Tie"),
    "thailand": ("Chanathip Songkrasin", "Theerathon Bunmathan", "Teerasil Dangda", "Supachok Sarachat",
                 "Kawin Thamsatchanan", "Sarach Yooyen", "Thitipan Puangchan", "Adisorn Promrak",
                 "Peeradon Chamratsamee", "Sasalak Haiprakhon", "Nicolas Mickelson", "Suphanat Mueanta",
                 "Nattapol Jaroensuk", "Panathip Jeunjai", "Phithak Phaphimon", "Chayapipat Supaporn",
                 "Kritsada Kaman", "Tanaboon Kesarat", "Phanuwat Chinwong", "Worrawoot Srimaka", "Kiatisuk Senamuang",
                 "Teerathep Winothai", "Sutee Suksomkit", "Datsakorn Thonglao", "Sinthaweechai Hathairattanakool",
                 "Suree Sukha", "Thirapong Wiriyamongkol", "Piyapong Pue-on"),
    "vietnam": ("Nguyen Quang Hai", "Nguyen Cong Phuong", "Do Duy Manh", "Que Ngoc Hai", "Dang Van Lam",
                "Nguyen Tien Linh", "Doan Van Hau", "Nguyen Hoang Duc", "Nguyen Van Toan", "Phan Van Duc",
                "Vu Van Thanh", "Nguyen Thanh Chung", "Ho Tan Tai", "Nguyen Van Quyet", "Le Van Xuan",
                "Ngo Hoang Thinh", "Nguyen Trong Hoang", "Nguyen Phong Hong Duy", "Bui Tien Dung", "Tran Ba Khoi",
                "Le Cong Vinh", "Nguyen Anh Duc", "Pham Thanh Luong", "Nguyen Hong Son", "Vu Nhu Thanh"),
    "indonesia": ("Marc Klok", "Asnawi Mangkualam", "Elkan Baggott", "Witan Sulaeman", "Egy Maulana Vikri",
                  "Saddil Ramdani", "Yakob Sayuri", "Ricky Kambuaya", "Pratama Arhan", "Rizky Ridho",
                  "Fachruddin Aryanto", "Syahrul Trisna", "Nadeo Argawinata", "Alfeandra Dewangga", "Justin Hubner",
                  "Ivar Jenner", "Marselino Ferdinan", "Rafael Struick", "Ramadhan Sananta", "Abimanyu Sakti",
                  "Bambang Pamungkas", "Rachmat Irianto", "Syahrian Abimanyu", "Yanto Basna"),
    "india": ("Sunil Chhetri", "Sandesh Jhingan", "Gurpreet Singh Sandhu", "Anirudh Thapa", "Brandon Fernandes",
              "Manvir Singh", "Lallianzuala Chhangte", "Ishan Pandita", "Rahul Bheke", "Subhasish Bose",
              "Ashique Kuruniyan", "Akash Mishra", "Jeakson Singh", "Naorem Mahesh Singh", "Udanta Singh",
              "Sahal Abdul Samad", "Anwar Ali", "Farukh Choudhary", "Liston Colaco", "Amrinder Singh",
              "Seriton Fernandes", "Vikram Partap Singh", "Nikhil Poojary", "Simranjeet Singh", "Bhaichung Bhutia",
              "I.M. Vijayan", "Jeje Lalpekhlua"),
    "saudi_arabia": ("Salem Al-Dawsari", "Mohammed Al-Owais", "Firas Al-Buraikan", "Salman Al-Faraj",
                     "Mohammed Kanno", "Abdulellah Al-Malki", "Ali Al-Bulaihi", "Hassan Al-Tambakti",
                     "Saud Abdulhamid", "Yasser Al-Shahrani", "Sultan Al-Ghannam", "Nasser Al-Dawsari",
                     "Saleh Al-Shehri", "Sami Al-Najei", "Khalid Al-Ghannam", "Hattan Bahebri", "Abdullah Otayf",
                     "Abdulelah Al-Amri", "Mohammed Al-Breik", "Fahad Al-Muwallad", "Nawaf Al-Aqidi", "Ali Al-Hassan",
                     "Musab Al-Juwayr", "Abdullah Al-Hamdan", "Sami Al-Jaber", "Majed Abdullah", "Yasser Al-Qahtani",
                     "Mohammed Noor"),
    "uae": ("Omar Abdulrahman", "Ali Mabkhout", "Ahmed Khalil", "Ismail Al-Hammadi", "Khalid Eisa", "Ali Khaseif",
            "Bandar Al-Ahbabi", "Mohammed Al-Attas", "Walid Abbas", "Mahmoud Khamees", "Majed Hassan",
            "Khamis Esmail", "Tariq Ahmed", "Mohammed Habib", "Abdullah Ramadan", "Sultan Adil", "Fabio Lima",
            "Caio Canedo", "Harib Abdullah", "Yahya Al-Ghassani", "Salem Saleh", "Ali Saleh", "Khalil Ibrahim",
            "Mubarak Boussafa", "Ismail Matar", "Adnan Al Talyani", "Amer Abdulrahman"),
    "iran": ("Mehdi Taremi", "Sardar Azmoun", "Alireza Jahanbakhsh", "Ehsan Hajsafi", "Saeid Ezatolahi",
             "Alireza Beiranvand", "Ramin Rezaeian", "Milad Mohammadi", "Majid Hosseini", "Shoja Khalilzadeh",
             "Hossein Kanaani", "Omid Ebrahimi", "Saman Ghoddos", "Karim Ansarifard", "Mahdi Ghayedi",
             "Allahyar Sayyadmanesh", "Mohammad Mohebi", "Payam Niazmand", "Sadegh Moharrami", "Javad Ahmadi",
             "Ahmad Nourollahi", "Vahid Amiri", "Mehdi Pouraliganji", "Mohammad Hossein Kanani", "Ali Daei",
             "Javad Nekounam", "Mehdi Mahdavikia", "Karim Bagheri"),
    "australia": ("Mathew Ryan", "Aaron Mooy", "Jackson Irvine", "Jamie Maclaren", "Milos Degenek", "Aziz Behich",
                  "Awer Mabil", "Riley McGree", "Connor Metcalfe", "Harry Souttar", "Nathaniel Atkinson",
                  "Kusini Yengi", "Craig Goodwin", "Liam Miller", "Mitchell Duke", "Tom Rogic", "Ajdin Hrustic",
                  "Martin Boyle", "Dylan McGowan", "Joe Gauci", "Kye Rowles", "Tom Glover", "Cameron Devlin",
                  "Ryan Strain", "Mark Viduka", "Harry Kewell", "Tim Cahill", "John Aloisi"),
    "jamaica": ("Leon Bailey", "Andre Blake", "Kemar Lawrence", "Shamar Nicholson", "Michail Antonio",
                "Ravel Morrison", "Damion Lowe", "Michael Hector", "Alvas Powell", "Kevon Lambert", "Bobby Reid",
                "Ethan Pinnock", "Devon Williams", "Andre Gray", "Daniel Johnson", "Demarai Gray", "Collin Anderson",
                "Brian Johnson", "Ricardo Fuller", "Deshane Beckford", "Luton Shelton", "Theodore Whitmore",
                "Ricardo Gardner", "Rodolph Austin", "Marlon King", "Darren Mattocks", "Kemar Roofe"),
    "usa": ("Christian Pulisic", "Weston McKennie", "Tyler Adams", "Gio Reyna", "Antonee Robinson", "Matt Turner",
            "Sergino Dest", "Chris Richards", "Yunus Musah", "Tim Weah", "Brenden Aaronson", "Ricardo Pepi",
            "Folarin Balogun", "Josh Sargent", "Tim Ream", "Cameron Carter-Vickers", "Malik Tillman", "Haji Wright",
            "Djordje Mihailovic", "Jordan Morris", "Ethan Horvath", "Auston Trusty", "Johnny Cardoso",
            "Luca de la Torre", "Landon Donovan", "Brian McBride", "Carlos Bocanegra", "Brad Friedel"),
    "canada": ("Alphonso Davies", "Jonathan David", "Cyle Larin", "Stephen Eustaquio", "Tajon Buchanan",
               "Milan Borjan", "Kamal Miller", "Mark-Anthony Kaye", "Alistair Johnston", "Richie Laryea",
               "Ismael Kone", "Sam Adekugbe", "Lucas Cavallini", "Jonathan Osorio", "Scott Kennedy", "Maxime Crepeau",
               "Dominick Zator", "Moise Bombito", "Liam Millar", "Ali Ahmed", "Zachary McGraw", "Dayne St. Clair",
               "Jacob Shaffelburg", "Ike Ugbo", "Paul Stalteri", "Julian de Guzman", "Dwayne De Rosario",
               "Pat Onstad"),
    "uruguay": ("Luis Suarez", "Federico Valverde", "Edinson Cavani", "Ronald Araujo", "Darwin Nunez",
                "Rodrigo Bentancur", "Jose Maria Gimenez", "Sergio Rochet", "Nicolas De la Cruz",
                "Giorgian De Arrascaeta", "Manuel Ugarte", "Matias Vecino", "Nahitan Nandez", "Facundo Pellistri",
                "Maximiliano Araujo", "Sebastian Caceres", "Agustin Canobbio", "Brian Rodriguez", "Joel Malo",
                "Mathias Olivera", "Diego Godin", "Jonathan Rodriguez", "Facundo Torres", "Gastón Hernandez",
                "Walter Gargano", "Nicolas Lodeiro", "Maxi Pereira", "Sebastian Abreu"),
    "paraguay": ("Miguel Almiron", "Julio Enciso", "Antonio Sanabria", "Gustavo Gomez", "Fabian Balbuena",
                 "Derlis Gonzalez", "Richard Sanchez", "Diego Gomez", "Carlos Gonzalez", "Junior Alonso",
                 "Matias Rojas", "Angel Romero", "Roberto Fernandez", "Santiago Arzamendia", "Juan Escobar",
                 "Robert Rojas", "Blas Riveros", "Andres Cubas", "Mathias Villasanti", "Manuel Villalba",
                 "Jose Luis Chilavert", "Carlos Gamarra", "Denis Caniza", "Salvador Cabanas", "Justo Villar",
                 "Nelson Valdez", "Celso Ortiz", "Roque Santa Cruz"),
    "ecuador": ("Enner Valencia", "Moises Caicedo", "Pervis Estupinan", "Piero Hincapie", "Willian Pacho",
                "Gonzalo Plata", "Jeremy Sarmiento", "Carlos Gruezo", "Hernan Galindez", "Angelo Preciado",
                "Felix Torres", "Robert Arboleda", "Jose Cifuentes", "Kendry Paez", "Kevin Rodriguez",
                "Jordy Caicedo", "Alan Franco", "Leonardo Campana", "Alexander Dominguez", "Jhegson Mendez",
                "Christian Noboa", "Pervis Castelan", "Byron Castillo", "Diego Palacios", "Agustin Delgado",
                "Ivan Kaviedes", "Walter Ayovi"),
    "bolivia": ("Marcelo Moreno", "Carlos Lampe", "Javier Ares", "Juan Arce", "Alejandro Chumacero", "Diego Bejarano",
                "Jose Sagredo", "Ramiro Vaca", "Rodrigo Ramallo", "Gilbert Alvarez", "Leonardo Justiniano",
                "Erwin Saavedra", "Adrian Jusino", "Luis Haquin", "Mauricio Cuellar", "Bruno Miranda", "Henry Vaca",
                "Carmelo Algaranaz", "Rudy Barrientos", "Jose Carlos Barba", "Marco Etcheverry", "Milton Melgar",
                "Julio Baldivieso", "Erwin Sanchez", "Jaime Moreno", "Ronald Raldes", "Miguel Rimba"),
    "venezuela": ("Salomon Rondon", "Yangel Herrera", "Josef Martinez", "Tomas Rincon", "Darwin Machis",
                  "Jefferson Savarino", "Yeferson Soteldo", "Ronald Hernandez", "Wuilliams Velasquez",
                  "Alexander Gonzalez", "Roberto Rosales", "Junior Moreno", "Eduard Bello", "Samuel Sosa",
                  "Cesar Gonzalez", "Rafael Romo", "Christian Makoun", "Jhon Chancellor", "Wilker Angel",
                  "Andres Ponce", "Jose Manuel Rey", "Renny Vega", "Fernando Amorebieta", "Juan Arango",
                  "Giancarlo Maldonado", "Ronald Vargas", "Alejandro Moreno", "Frank Feltscher"),
    "costarica": ("Keylor Navas", "Bryan Ruiz", "Joel Campbell", "Celso Borges", "Francisco Calvo", "Oscar Duarte",
                  "Yeltsin Tejeda", "Kendall Waston", "Patrick Sequeira", "Juan Pablo Vargas", "Anthony Contreras",
                  "Alvaro Zamora", "Brandon Aguilera", "Manfred Ugalde", "Jefry Valverde", "Orlando Galo",
                  "Keysher Fuller", "Joseph Mora", "Carlos Mora", "Kenneth Vargas", "Walter Centeno",
                  "Paulo Wanchope", "Hernan Medford", "Ronald Gomez", "Mauricio Solis", "Leonel Moreira",
                  "Johan Venegas", "Michael Umana"),
    "panama": ("Adalberto Carrasquilla", "Michael Murillo", "Anibal Godoy", "Alberto Quintero", "Eric Davis",
               "Fidel Escobar", "Edgar Barcenas", "Ismael Diaz", "Cesar Blackman", "Rolando Blackburn",
               "Gabriel Torres", "Orlando Mosquera", "Jose Calderon", "Harold Cummings", "Andres Andrade",
               "Ivan Anderson", "Cristian Martinez", "Jose Fajardo", "Freddy Gondola", "Abdiel Ayarza", "Blas Perez",
               "Ricardo Phillips", "Luis Tejada", "Felipe Baloy", "Jaime Penedo", "Roman Torres", "Valentin Pimentel",
               "Roderick Miller"),
    "honduras": ("Luis Palma", "Maynor Figueroa", "Alberth Elis", "Anthony Lozano", "Emilio Izaguirre",
                 "Roman Castillo", "Rigoberto Rivas", "Andy Najar", "Bryan Acosta", "Diego Rodriguez",
                 "Juan Adolfo Leiva", "Kevin Lopez", "Carlo Costly", "Boniek Garcia", "Jorge Alvarez",
                 "Mario Martinez", "Luis Lopez Fernandez", "Fabricio Silva", "Jason Garcia", "Ruben Rivera",
                 "Wilson Palacios", "Carlos Pavon", "Amado Guevara", "Ramon Nunez", "Julio de Leon", "Danilo Turcios",
                 "Hendry Thomas", "Jerry Bengtson"),
    "dominican_republic": ("Junior Firpo", "Peter Gonzalez", "Dorny Romero", "Edison Azcona", "Mariano Diaz",
                           "Nowend Lorenzo", "Heinz Moschlin", "Rafael Nunez", "Michael Peralta", "Luiyi De Leon",
                           "Alvaro Rogel", "Victor Fernandez", "Noel Mora", "William Sancley", "Ronny Balseca",
                           "Jean Carlos Lopez", "Christopher Fernandez", "Jovanny Sanchez", "Dariel Molina",
                           "Alexander Alvarez", "Ronaldo Vasquez", "Miguel Lloyd", "Edwuin Encarnacion"),
    "new_zealand": ("Chris Wood", "Ryan Nelsen", "Michael Boxall", "Winston Reid", "Kosta Barbarouses",
                    "Libby Cacace", "Sarpreet Singh", "Marko Stamenic", "Tim Payne", "Joe Bell", "Elijah Just",
                    "Callum McCowatt", "Andre de Jong", "Nando Pijnaker", "Alex Greive", "Ben Waine",
                    "Matthew Garbett", "Stefan Marinovic", "Clayton Lewis", "Max Crocombe", "Wynton Rufer",
                    "Vaughan Coveny", "Rory Fallon", "Ivan Vicelich", "Shane Smeltz", "Steve Sumner", "Brian Turner"),
    "philippines": ("Neil Etheridge", "Kevin Ray Mendoza", "Patrick Reichelt", "Manny Ott", "Jarvey Gayoso",
                    "Stephan Schrock", "Bienvenido Maranon", "Javier Patino", "Michael Farenas", "Daisuke Sato",
                    "Luke Woodland", "Martin Steuble", "Amin Nazari", "Mark Swainsthall", "Jesse Curran",
                    "Joshua Grommen", "Sean Fitzgerald", "Simen Nygard", "Dallas Oquendo", "Marvin Angeles",
                    "Phil Younghusband", "James Younghusband", "Angel Guirado", "John Marwin Angeles"),
    "kazakhstan": ("Baktiyar Zainutdinov", "Bauyrzhan Islamkhan", "Abat Aimbetov", "Islambek Kuat",
                   "Serikzhan Muzhikov", "Dmitriy Shomko", "Yuriy Pertsukh", "Aleksandr Marochkin", "Dmitriy Borodin",
                   "Nuraly Alip", "Yerkebulan Tungyshbayev", "Azat Nurgaliyev", "Maxim Fedin", "Temirlan Yerlanov",
                   "Askhat Tagybergen", "Georgiy Zhukov", "Arman Kenesov", "Yeldos Akhmetov", "Timur Dosmagambetov",
                   "Vladislav Vasilyev", "Aleksey Shchetkin", "Dmitri Shomko", "Marat Bystrov"),
    "uzbekistan": ("Eldor Shomurodov", "Odil Ahmedov", "Khojimat Erkinov", "Abdukodir Khusanov", "Javokhir Sidikov",
                   "Jaloliddin Masharipov", "Otabek Shukurov", "Azizbek Turgunboev", "Rustam Ashurmatov",
                   "Sherzod Nasrullaev", "Dostonbek Khamdamov", "Igor Sergeev", "Ulugbek Bakhromov",
                   "Abbosbek Fayzullaev", "Khusain Norchaev", "Utkir Yusupov", "Abduvohid Nematov",
                   "Akmal Shorakhmedov", "Sardor Rashidov", "Ilhom Komilov", "Mirjalol Qosimov", "Server Djeparov",
                   "Jafar Irismetov", "Marat Bikmaev", "Viktor Karpenko", "Ahmadjon Akramov", "Timur Kapadze",
                   "Anzur Ismailov"),
    "qatar": ("Akram Afif", "Almoez Ali", "Hassan Al-Haydos", "Abdulaziz Hatem", "Bassam Al-Rawi", "Karim Boudiaf",
              "Pedro Miguel", "Saad Al-Sheeb", "Meshaal Barsham", "Boualem Khoukhi", "Abdelkarim Hassan",
              "Assim Madibo", "Mohammed Waad", "Ahmed Alaaeldin", "Yusuf Abdulraziq", "Homam Ahmed",
              "Naif Al-Hadhrami", "Khalid Muneer", "Tarek Salman", "Jassem Al-Adama"),
    "bahrain": ("Sayed Mohammed Jaffer", "Waleed Al-Hayam", "Mahdi Abduljabbar", "Komail Al-Aswad", "Ali Madan",
                "Sayed Mahdi Baqer", "Mohamed Marhoon", "Hashim Sayed Isa", "Sayed Dhiya Saeed", "Ahmed Bughammar",
                "Ibrahim Luthfullah", "Mohammed Al-Hardan", "Yusuf Helal", "Abdulwahab Al-Malood", "Hasan Madan",
                "Jasim Al-Shaikh", "Ahmed Al-Safi", "Salem Al-Dawani", "Mohamed Adel", "Ismail Abdullatif",
                "Mohamed Salmeen", "Kamil Al-Aswad", "Jassim Al-Shaikh", "Abdulwahab Al-Safi"),
    "kuwait": ("Youssef Nasser", "Bader Al-Mutawa", "Fahad Al-Harbi", "Khaled Al-Rashidi", "Faisal Zayed",
               "Sulaiman Abdulghafoor", "Abdullah Al-Buloushi", "Meshari Al-Enezi", "Sultan Al-Enezi",
               "Mobarak Al-Fnaiteel", "Dhari Al-Anzi", "Mohammed Al-Fadhli", "Redha Hani", "Talakk Al-Braykan",
               "Ahmad Al-Dhefiri", "Khalid El-Awadhi", "Omar Al-Hazza", "Nasser Al-Azemi", "Fawaz Al-Ajmi",
               "Bader Al-Otaibi", "Bashar Abdullah", "Jasem Al-Huwaidi", "Yousef Al-Sulaiman", "Nasser Al-Shemmari",
               "Fahad Al-Enezi", "Abdullah Al-Buraiki", "Khalid Al-Mutairi"),
    "oman": ("Ali Al-Habsi", "Ahmed Al-Mahaijri", "Mohsin Al-Khaldi", "Saad Al-Mukhaini", "Harib Al-Saadi",
             "Jameel Al-Yahmadi", "Salaah Al-Yahyaei", "Abdulaziz Al-Muqbali", "Mahmood Al-Mushaifri",
             "Khalid Al-Hajri", "Faiz Al-Rushaidi", "Muhsen Al-Ghassani", "Amjad Al-Harthi", "Zahir Al-Aghbari",
             "Rabia Al-Alawi", "Arshad Al-Alawi", "Abdullah Al-Farsi", "Saif Al-Muqbali", "Yaqoob Al-Alawi",
             "Bader Al-Busaidi", "Ahmed Mubarak", "Imad Al-Hosni", "Fawzi Bashir", "Hassan Mudhaf",
             "Badar Al-Maimani", "Mohammed Al-Ghassani", "Raed Al-Balushi"),
    "jordan": ("Musa Al-Taamari", "Yazan Al-Naimat", "Yazeed Abulaila", "Abdullah Al-Fakhouri", "Yazan Al-Arab",
               "Baraa Marei", "Abdallah Nasib", "Tareq Khattab", "Mohammad Abu Hashesh", "Nizar Al-Rashdan",
               "Rajaei Ayed", "Mahmoud Al-Mardi", "Ali Olwan", "Saleh Rateb", "Sufian Al-Khawaldeh",
               "Husam Abu Samra", "Baha Ababneh", "Mohammad Al-Nemer", "Wesam Al-Sabateen", "Loa'i Al-Amayreh",
               "Amer Deeb", "Baha Faisal", "Mousa Suleiman", "Thaer Bawab", "Hamza Al-Dardour", "Abdallah Deeb",
               "Yaseen Al-Bakhit", "Hassan Abdel-Fattah"),
    "lebanon": ("Hassan Maatouk", "Mohamad Haidar", "Ali Al-Haff", "Nader Matar", "Walid Ismail", "Joan Oumari",
                "Maher Sabra", "Mostafa Matar", "Kassem El Zein", "Mohammad Zaher", "Soony Saad", "Hilal Al-Helwe",
                "Karim Darwich", "Felix Melki", "Omar Boustani", "Mehdi Khalil", "Bassel Jradi", "Ahmad Hijazi",
                "Moussa Al-Sayed", "Khalil Bader", "Roda Antar", "Abbas Ahmed Atwi", "Moussa Hojeij", "Daniel Lajud",
                "Hassan Chaito"),
    "syria": ("Omar Al-Somah", "Omar Khribin", "Mahmoud Al-Mawas", "Hussein Al-Mahmoud", "Ibrahim Alma",
              "Ahmad Madania", "Tamer Haj Mohamad", "Mohammed Osman", "Aias Aosman", "Youssef Al-Ali", "Thaer Krouma",
              "Mayaz Ibrahim", "Firas Al-Khatib", "Abdul Malek Anizan", "Mohammed Mardiki", "Samir Gurbal",
              "Adeeb Al-Zuhair", "Amjad Al-Jassim", "Khaled Kerdghali", "Maher Khennani", "Wael Ayan", "Moayad Ajan",
              "Hamid Mido", "Jehad Al-Hussain"),
    "iraq": ("Ayman Hussein", "Alaa Abbas", "Mohanad Ali", "Bashar Resan", "Hussein Ali", "Safaa Hadi",
             "Jalal Hassan", "ibrahim Bayesh", "Ahmed Yasin Ghani", "Ali Adnan", "Omer Mohammed", "Amjad Attwan",
             "Rebin Sulaka", "Bassam Shakir", "Sherko Karim", "Osama Rashid", "Humam Tariq", "Ahmad Ibrahim",
             "Mustafa Natiq", "Younis Mahmoud", "Nashat Akram", "Ahmed Radhi", "Hawar Mulla Mohammed", "Jassim Swadi",
             "Abdul-Wahab Abu Al-Hail", "Alaa Abdul-Zahra", "Basem Abbas"),
    "palestine": ("Oday Dabbagh", "Musab Al-Battat", "Mohammed Rashid", "Tamer Seyam", "Yasser Hamed",
                  "Michel Termanini", "Hamed Al-Hamada", "Abdullah Jaber", "Jonathan Cantillana", "Islam Batran",
                  "Ahmed Al-Zarw", "Khader Yousef", "Sameh Maraaba", "Khaled Hamed", "Yazan Al-Amir",
                  "Mohammed Saleh", "Abdelatif Al-Bahdari", "Mousa Farawi", "Raed Fares", "Layth Kharoub",
                  "Abdelatif Bahdari", "Saeb Jendeya", "Khaled Salem", "Yashir Islame", "Muhammad Bassim"),
    "latin_america": ("Zico", "Diego Maradona", "Romario", "Paolo Guerrero", "Claudio Pizarro", "Cesar Cueto",
                      "Hugo Sanchez", "Rene Higuita"),
    "caribbean": ("Russell Latapy", "Shaka Hislop", "Stern John", "Dennis Lawrence", "Joevin Jones", "Duckens Nazon",
                  "Ataullah Guerra"),
    "west_africa": ("El Hadji Diouf", "Jay-Jay Okocha", "Nwankwo Kanu", "Roger Milla", "Didier Drogba", "Yaya Toure",
                    "Samuel Eto'o", "Salomon Kalou", "Rigobert Song", "Youssouf Mulumbu"),
    "east_africa": ("Geoffrey Massa", "Hassan Wasswa", "Emmanuel Okwi", "Mbwana Samatta", "Meddie Kagere",
                    "Frank Tumwesigye"),
    "southern_africa": ("Peter Ndlovu", "Bruce Grobbelaar", "Benjani Mwaruwari", "Rainford Kalaba",
                        "Christopher Katongo", "Emmanuel Mayuka", "Manucho", "Fabrice Akwa"),
    "balkans": ("Zlatan Muslimovic", "Sejad Salihovic", "Stevan Jovetic", "Goran Pandev", "Elvir Baljic",
                "Edin Visca", "Milan Djuricic", "Haris Handzic"),
    "east_europe": ("Alexander Hleb", "Henrikh Mkhitaryan", "Jano Ananidze", "Giorgi Loria", "Serghei Covalciuc",
                    "Gurban Gurbanov", "Yura Movsisyan", "Tomas Danilevicius"),
    "asia_se": ("Aung Thu", "Maung Maung Lwin", "Kyaw Ko Ko", "Yan Naing Oo", "Chan Vathanaka", "Prak Mony Udom",
                "Lwin Moe Aung", "Hein Htet Aung"),
    "central_asia": ("Edgar Bernhardt", "Manuchehr Dzhalilov", "Dovran Orazov", "Farrukh Shoimurodov"),
    "south_asia": ("Jamal Bhuiyan", "Saddam Hussain", "Ali Ashfaq", "Bimal Gharti Magar", "Kiran Chemjong",
                   "Ahmed Nazeer", "Hassan Naiz", "Ali Fasir"),
    "arabian": ("Sami Al-Jaber", "Majed Abdullah", "Yasser Al-Qahtani", "Nawaf Al-Abed", "Mohammed Noor",
                "Amer Abdulrahman", "Ismail Matar", "Faisal Al-Dakhil"),
    "oceania": ("Marco Rojas", "Tommy Semmy", "Roy Krishna", "Alwin Komolong", "Nigel Dabinyaba", "Emmanuel Poila",
                "Petero Daunivucu", "Brian Kaltak"),
    "polynesia": ("Roy Krishna", "Brian Kaltak", "Tommy Semmy", "Marama Vahirua", "Steevy Chong Hue", "Teaonui Tehau",
                  "Nicolas Vallar", "Cedric Pothin"),
    "levant": ("Roda Antar", "Hassan Maatouk", "Omar Al-Somah", "Osama Omari", "Mahmoud Al-Mawas", "Dani Al-Basha"),
}


_COUNTRY_ALIASES = {
    "east_africa": ("Victor Wanyama", "Michael Olunga", "Dennis Oliech", "McDonald Mariga", "Ali Shibani",
                    "Mwadini Iddi", "Emmanuel Okwi", "Farouk Miya", "Denis Onyango", "Khalid Aucho", "Abdu Lumala",
                    "Muzamil Mabrouk", "Salum Khamis", "Mbwana Samatta", "Simon Msuva", "Shabani Nditi",
                    "Feisal Salum", "Jonas Mkude", "Getaneh Kebede", "Shimelis Bekele"),
    "west_africa": ("Didier Drogba", "Samuel Eto'o", "Yaya Toure", "Asamoah Gyan", "Victor Osimhen", "Nicolas Pepe",
                    "Wilfried Zaha", "Keita Balde", "Pierre-Emerick Aubameyang", "Sadio Mane", "Naby Keita",
                    "Mohamed Diame", "Cheick Diabate", "Jean Michael Seri", "Abdoulaye Doucoure", "Amadou Haidara",
                    "Ibrahima Ndiaye", "Mamadou Sakho", "Ismael Bennacer", "Franck Kessie"),
    "caribbean": ("Dwight Yorke", "Russell Latapy", "Cornell Glen", "Kevin Molino", "Kenwyne Jones", "Carlos Edwards",
                  "Shaka Hislop", "Stern John", "Jason Scotland", "Brent Sancho", "Marvin Andrews", "Aurtis Whitley",
                  "Curtis Gonzales", "Clyde Leon", "Christopher Birchall", "Trent Noel", "Joevin Jones",
                  "Andre Boucaud", "Levi Garcia", "Khaleem Hyland"),
    "latin_america": ("Luis Suarez", "Radamel Falcao", "Lionel Messi", "Neymar", "Alexis Sanchez", "Edinson Cavani",
                      "James Rodriguez", "Vinicius Junior", "Rodrigo De Paul", "Arturo Vidal", "Hirving Lozano",
                      "Gabriel Jesus", "Yerry Mina", "Gianluca Lapadula", "Keylor Navas", "Enner Valencia",
                      "Salomon Rondon", "Miguel Almiron", "Jefferson Farfan", "Marco Fabian"),
    "palestine": ("Oday Dabbagh", "Musab Al-Battat", "Mohammed Rashid", "Tamer Seyam", "Yasser Hamed",
                  "Michel Termanini", "Hamed Al-Hamada", "Abdullah Jaber", "Jonathan Cantillana", "Islam Batran",
                  "Ahmed Al-Zarw", "Khader Yousef", "Sameh Maraaba", "Khaled Hamed", "Yazan Al-Amir",
                  "Mohammed Saleh", "Abdelatif Al-Bahdari", "Mousa Farawi", "Raed Fares", "Layth Kharoub"),
    "iraq": ("Ayman Hussein", "Alaa Abbas", "Mohanad Ali", "Bashar Resan", "Hussein Ali", "Safaa Hadi",
             "Jalal Hassan", "ibrahim Bayesh", "Ahmed Yasin Ghani", "Ali Adnan", "Omer Mohammed", "Amjad Attwan",
             "Rebin Sulaka", "Bassam Shakir", "Sherko Karim", "Osama Rashid", "Humam Tariq", "Ahmad Ibrahim",
             "Mustafa Natiq", "Younis Mahmoud"),
    "syria": ("Omar Al-Somah", "Omar Khribin", "Mahmoud Al-Mawas", "Hussein Al-Mahmoud", "Ibrahim Alma",
              "Ahmad Madania", "Tamer Haj Mohamad", "Mohammed Osman", "Aias Aosman", "Youssef Al-Ali", "Thaer Krouma",
              "Mayaz Ibrahim", "Firas Al-Khatib", "Abdul Malek Anizan", "Mohammed Mardiki", "Samir Gurbal",
              "Adeeb Al-Zuhair", "Amjad Al-Jassim", "Khaled Kerdghali", "Maher Khennani"),
    "lebanon": ("Hassan Maatouk", "Mohamad Haidar", "Ali Al-Haff", "Nader Matar", "Walid Ismail", "Joan Oumari",
                "Maher Sabra", "Mostafa Matar", "Kassem El Zein", "Mohammad Zaher", "Soony Saad", "Hilal Al-Helwe",
                "Karim Darwich", "Felix Melki", "Omar Boustani", "Mehdi Khalil", "Bassel Jradi", "Ahmad Hijazi",
                "Moussa Al-Sayed", "Khalil Bader"),
    "jordan": ("Musa Al-Taamari", "Yazan Al-Naimat", "Yazeed Abulaila", "Abdullah Al-Fakhouri", "Yazan Al-Arab",
               "Baraa Marei", "Abdallah Nasib", "Tareq Khattab", "Mohammad Abu Hashesh", "Nizar Al-Rashdan",
               "Rajaei Ayed", "Mahmoud Al-Mardi", "Ali Olwan", "Saleh Rateb", "Sufian Al-Khawaldeh",
               "Husam Abu Samra", "Baha Ababneh", "Mohammad Al-Nemer", "Wesam Al-Sabateen", "Loa'i Al-Amayreh"),
    "oman": ("Ali Al-Habsi", "Ahmed Al-Mahaijri", "Mohsin Al-Khaldi", "Saad Al-Mukhaini", "Harib Al-Saadi",
             "Jameel Al-Yahmadi", "Salaah Al-Yahyaei", "Abdulaziz Al-Muqbali", "Mahmood Al-Mushaifri",
             "Khalid Al-Hajri", "Faiz Al-Rushaidi", "Muhsen Al-Ghassani", "Amjad Al-Harthi", "Zahir Al-Aghbari",
             "Rabia Al-Alawi", "Arshad Al-Alawi", "Abdullah Al-Farsi", "Saif Al-Muqbali", "Yaqoob Al-Alawi",
             "Bader Al-Busaidi"),
    "kuwait": ("Youssef Nasser", "Bader Al-Mutawa", "Fahad Al-Harbi", "Khaled Al-Rashidi", "Faisal Zayed",
               "Sulaiman Abdulghafoor", "Abdullah Al-Buloushi", "Meshari Al-Enezi", "Sultan Al-Enezi",
               "Mobarak Al-Fnaiteel", "Dhari Al-Anzi", "Mohammed Al-Fadhli", "Redha Hani", "Talakk Al-Braykan",
               "Ahmad Al-Dhefiri", "Khalid El-Awadhi", "Omar Al-Hazza", "Nasser Al-Azemi", "Fawaz Al-Ajmi",
               "Bader Al-Otaibi"),
    "bahrain": ("Sayed Mohammed Jaffer", "Waleed Al-Hayam", "Mahdi Abduljabbar", "Komail Al-Aswad", "Ali Madan",
                "Sayed Mahdi Baqer", "Mohamed Marhoon", "Hashim Sayed Isa", "Sayed Dhiya Saeed", "Ahmed Bughammar",
                "Ibrahim Luthfullah", "Mohammed Al-Hardan", "Yusuf Helal", "Abdulwahab Al-Malood", "Hasan Madan",
                "Jasim Al-Shaikh", "Ahmed Al-Safi", "Salem Al-Dawani", "Mohamed Adel", "Ismail Abdullatif"),
    "qatar": ("Akram Afif", "Almoez Ali", "Hassan Al-Haydos", "Abdulaziz Hatem", "Bassam Al-Rawi", "Karim Boudiaf",
              "Pedro Miguel", "Saad Al-Sheeb", "Meshaal Barsham", "Boualem Khoukhi", "Abdelkarim Hassan",
              "Assim Madibo", "Mohammed Waad", "Ahmed Alaaeldin", "Yusuf Abdulraziq", "Homam Ahmed",
              "Naif Al-Hadhrami", "Khalid Muneer", "Tarek Salman", "Jassem Al-Adama"),
    "uzbekistan": ("Eldor Shomurodov", "Odil Ahmedov", "Khojimat Erkinov", "Abdukodir Khusanov", "Javokhir Sidikov",
                   "Jaloliddin Masharipov", "Otabek Shukurov", "Azizbek Turgunboev", "Rustam Ashurmatov",
                   "Sherzod Nasrullaev", "Dostonbek Khamdamov", "Igor Sergeev", "Ulugbek Bakhromov",
                   "Abbosbek Fayzullaev", "Khusain Norchaev", "Utkir Yusupov", "Abduvohid Nematov",
                   "Akmal Shorakhmedov", "Javokhir Sidikov", "Ilhom Komilov"),
    "kazakhstan": ("Baktiyar Zainutdinov", "Bauyrzhan Islamkhan", "Abat Aimbetov", "Islambek Kuat",
                   "Serikzhan Muzhikov", "Dmitriy Shomko", "Yuriy Pertsukh", "Aleksandr Marochkin", "Dmitriy Borodin",
                   "Nuraly Alip", "Yerkebulan Tungyshbayev", "Azat Nurgaliyev", "Maxim Fedin", "Temirlan Yerlanov",
                   "Askhat Tagybergen", "Georgiy Zhukov", "Arman Kenesov", "Yeldos Akhmetov", "Timur Dosmagambetov",
                   "Vladislav Vasilyev"),
    "philippines": ("Neil Etheridge", "Kevin Ray Mendoza", "Patrick Reichelt", "Manny Ott", "Jarvey Gayoso",
                    "Stephan Schrock", "Bienvenido Maranon", "Javier Patino", "Michael Farenas", "Daisuke Sato",
                    "Luke Woodland", "Martin Steuble", "Amin Nazari", "Mark Swainsthall", "Jesse Curran",
                    "Joshua Grommen", "Sean Fitzgerald", "Simen Nygard", "Dallas Oquendo", "Marvin Angeles"),
    "new_zealand": ("Chris Wood", "Ryan Nelsen", "Michael Boxall", "Winston Reid", "Kosta Barbarouses",
                    "Libby Cacace", "Sarpreet Singh", "Marko Stamenic", "Tim Payne", "Joe Bell", "Elijah Just",
                    "Callum McCowatt", "Andre de Jong", "Nando Pijnaker", "Alex Greive", "Ben Waine",
                    "Matthew Garbett", "Stefan Marinovic", "Clayton Lewis", "Max Crocombe"),
    "uk": "england",
    "britain": "england",
    "great_britain": "england",
    "united_kingdom": "england",
    "america": "usa",
    "us": "usa",
    "czechia": "czech_republic",
    "korea": "south_korea",
    "brasil": "brazil",
    "cote_d_ivoire": "ivory_coast",
    "saudi": "saudi_arabia",
    "united_states": "usa",
    "united_arab_emirates": "uae",
    "korea_republic": "south_korea",
}


_REGION_MEMBERS = {
    "arabian": ("yemen", "libya"),
    "asia_se": ("malaysia", "singapore", "brunei", "myanmar", "cambodia", "laos", "timor_leste", "east_timor"),
    "balkans": ("bosnia", "herzegovina", "north_macedonia", "macedonia", "albania", "kosovo", "montenegro", "slovenia"),
    "caribbean": ("cuba", "haiti", "trinidad", "barbados", "bahamas", "antigua", "grenada", "saint_lucia", "dominica", "aruba", "curacao", "st_kitts", "st_vincent"),
    "central_asia": ("kyrgyzstan", "tajikistan", "turkmenistan", "mongolia"),
    "east_africa": ("ethiopia", "tanzania", "uganda", "rwanda", "burundi", "somalia", "eritrea", "djibouti", "south_sudan", "sudan"),
    "east_europe": ("belarus", "moldova", "lithuania", "latvia", "estonia", "georgia", "armenia", "azerbaijan"),
    "latin_america": ("guatemala", "el_salvador", "nicaragua", "belize", "suriname", "guyana", "french_guiana"),
    "levant": (),
    "oceania": ("papua_new_guinea", "solomon_islands", "vanuatu", "new_caledonia", "fiji", "kiribati", "tuvalu", "nauru", "marshall_islands", "micronesia", "palau"),
    "polynesia": ("samoa", "tonga", "cook_islands", "american_samoa", "french_polynesia", "tahiti", "niue", "wallis", "futuna"),
    "south_asia": ("pakistan", "bangladesh", "sri_lanka", "nepal", "bhutan", "maldives"),
    "southern_africa": ("zambia", "zimbabwe", "malawi", "namibia", "botswana", "lesotho", "eswatini", "swaziland", "angola", "mozambique", "madagascar", "mauritius", "comoros", "seychelles"),
    "west_africa": ("togo", "benin", "burkina", "mali", "niger", "guinea", "liberia", "sierra_leone", "gambia", "mauritania", "chad", "congo", "gabon", "equatorial_guinea", "senegal"),
}




# Real injury data, per position, expressed as 0..100 injury_prone
# traits on the same scale as :attr:`Player.personality.injury_prone`.
# Mean across top European leagues is ~30; wingers / strikers
# higher, centre-backs / keepers lower.
_INJURY_PRONE_BY_POSITION: Dict[str, float] = {
    "GK": 24.0,
    "CB": 24.0,
    "FB": 30.0,
    "DM": 28.0,
    "CM": 28.0,
    "AM": 32.0,
    "W": 36.0,
    "ST": 34.0,
}

# Per-position spread: 1 std-dev around the mean.  Wings / strikers
# have wider spread because their injury profiles vary more.
_INJURY_PRONE_SPREAD: Dict[str, float] = {
    "GK": 8.0, "CB": 8.0, "FB": 11.0, "DM": 10.0,
    "CM": 10.0, "AM": 11.0, "W": 13.0, "ST": 12.0,
}


def _roll_injury_prone(rng: RandomStream, position: str) -> float:
    """Sample a 0..100 injury_prone trait for ``position``."""
    mean = _INJURY_PRONE_BY_POSITION.get(position, 30.0)
    spread = _INJURY_PRONE_SPREAD.get(position, 11.0)
    val = rng.gauss(mean, spread)
    return max(5.0, min(95.0, val))


# ---------------------------------------------------------------------------
#  Tier-label to attribute-boost table
# ---------------------------------------------------------------------------
#
# Real-world rosters often carry a free-text tier label like
# ``"Good Striker"`` / ``"Defender"`` / ``"Average"`` next to each
# player.  These are noisy but informative: a "Good Striker" should
# genuinely be better at finishing and positioning than an
# "Average" CM with the same numeric rating.  The table below
# maps each known tier label to a small attribute boost
# (added to the rolled values, capped at 0..99).  Unknown labels
# fall through to no boost.

_TIER_BOOSTS: Dict[str, Dict[str, float]] = {
    "average": {},
    "defender": {"tackling": 4.0, "marking": 4.0, "jumping": 3.0,
                 "positioning": 2.0, "strength": 2.0},
    "good striker": {"finishing": 6.0, "positioning": 5.0, "composure": 3.0,
                     "shot_power": 2.0},
    "good midfielder": {"passing": 5.0, "vision": 4.0, "composure": 3.0,
                        "ball_control": 3.0},
    "good goalkeeper": {"gk_positioning": 6.0, "gk_reflexes": 5.0,
                        "gk_handling": 4.0, "gk_kicking": 2.0},
    "good defender": {"tackling": 5.0, "marking": 5.0, "jumping": 3.0,
                      "positioning": 3.0, "strength": 3.0},
    "promising": {"pace": 3.0, "acceleration": 3.0, "dribbling": 2.0,
                  "stamina": 2.0},
    "veteran": {"composure": 4.0, "positioning": 3.0, "stamina": -3.0,
                "pace": -3.0},
}


def _tier_boost(tier_label: str) -> Dict[str, float]:
    """Return the attribute-boost dict for ``tier_label`` (or empty)."""
    return dict(_TIER_BOOSTS.get(tier_label.lower(), {}))


def make_player(name: str, position: str, overall: float, rng: RandomStream,
                age: Optional[int] = None,
                real_roster: bool = False,
                tier_label: Optional[str] = None) -> Player:
    """One player from a target overall, with position-appropriate spread.

    ``real_roster=True`` marks the player as a named real-roster player
    (e.g. from a ``world_cup.py`` database); ``real_roster=False`` is
    the synthetic-generator path.  Real-roster players keep their
    supplied ``overall`` and ``age`` as-is; synthetic players roll
    their own age.

    ``tier_label`` is a free-text tier like ``"Good Striker"`` /
    ``"Defender"`` that nudges the player's attribute vector in the
    right direction.  See :data:`_TIER_BOOSTS` for the table.
    """
    rel = A.relevance(position)
    boost = _tier_boost(tier_label or "")

    def val(attr: str) -> float:
        w = rel.get(attr, 0.0)
        bias = (w - 0.95) * 6.0
        if attr in ("strength", "jumping") and position in ("CB", "ST", "DM", "GK"):
            bias += 3.0
        if attr in ("aggression", "tackling") and position in ("CB", "DM", "FB"):
            bias += 2.0
        if attr in ("dribbling", "pace", "acceleration") and position in ("W", "ST", "AM"):
            bias += 2.0
        v = overall + bias + boost.get(attr, 0.0) + rng.gauss(0.0, 7.0)
        return max(25.0, min(95.0, v))

    attrs = {a: val(a) for a in A.ALL_ATTRIBUTES}

    if real_roster:
        age = age if age is not None else 25
    else:
        age = age if age is not None else int(rng.randint(18, 34))
    phys = physique_for(position)
    height = rng.randint(*phys["height_cm"])
    weight = rng.randint(*phys["weight_kg"])

    if real_roster:
        personality = {
            "injury_prone": _roll_injury_prone(rng, position),
            "risk_taking": max(5.0, min(95.0, rng.gauss(50.0, 14.0))),
            "aggression_personality": max(5.0, min(95.0, rng.gauss(45.0, 14.0))),
            "confidence": max(5.0, min(95.0, rng.gauss(55.0, 12.0))),
            "leadership": max(5.0, min(95.0, rng.gauss(50.0, 15.0))),
            "consistency": max(5.0, min(95.0, rng.gauss(60.0, 12.0))),
            "injury_memory": 0.0,
        }
    else:
        personality = {
            "injury_prone": max(5.0, min(95.0, rng.gauss(25.0, 12.0) +
                                         (6.0 if position in ("W", "ST") else 0.0))),
            "risk_taking": max(5.0, min(95.0, rng.gauss(45.0, 18.0))),
            "aggression_personality": max(5.0, min(95.0, rng.gauss(45.0, 16.0))),
            "confidence": max(5.0, min(95.0, rng.gauss(50.0, 15.0))),
            "leadership": max(5.0, min(95.0, rng.gauss(40.0, 18.0))),
            "consistency": max(5.0, min(95.0, rng.gauss(55.0, 15.0))),
            "injury_memory": 0.0,
        }

    p = Player(name=name, position=position, attributes=attrs,
               personality=personality, age=age,
               foot=rng.choice(("R", "R", "R", "L")),
               height_cm=height, weight_kg=weight)
    setattr(p, "real_roster", bool(real_roster))
    setattr(p, "synthetic", not bool(real_roster))
    if tier_label:
        setattr(p, "tier_label", tier_label)
    return p



def _normalize_country(country):
    """Fold a free-text country into a canonical underscore key."""
    if not country:
        return ""
    folded = _uni.normalize("NFKD", str(country)).encode("ascii", "ignore")
    s = folded.decode("ascii").lower()
    s = _re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def is_national_team(name: str) -> bool:
    """True when a roster key is a country rather than a club.

    A key counts as a country when this module knows it as one: it has its
    own name pool, or it is listed as a member of a region.  Those teams must
    not be filled from a region pool, or they inherit another country's stars.
    """
    c = _normalize_country(name)
    if not c:
        return False
    if c in NAME_POOLS:
        return True
    if _COUNTRY_ALIASES.get(c) in NAME_POOLS:
        return True
    for members in _REGION_MEMBERS.values():
        if c in members:
            return True
    return False


def _pick_pool(country, allow_region: bool = True):
    """Map a country string to a NAME_POOLS entry (or None).

    ``allow_region=False`` restricts the lookup to the country's *own* name
    pool.  National teams use that, because a region pool holds stars from
    other countries: Benin fell back to west_africa and fielded Samuel Eto'o,
    Didier Drogba and Roger Milla, none of whom ever played for Benin.
    Clubs keep the region fallback, since foreign players at a club are real.
    """
    c = _normalize_country(country)
    if not c:
        return None
    direct = NAME_POOLS.get(c)
    if direct is not None:
        return direct
    full_alias = _COUNTRY_ALIASES.get(c)
    if full_alias and full_alias in NAME_POOLS:
        return NAME_POOLS[full_alias]
    for tok in c.split("_"):
        alias = _COUNTRY_ALIASES.get(tok)
        if alias and alias in NAME_POOLS:
            return NAME_POOLS[alias]
    # Substring matching is a *club-only* convenience.  Running it before
    # the ``allow_region`` gate let a national team inherit a neighbour's
    # pool whenever the names overlapped: "Niger" in "Nigeria",
    # "Ireland" in "Northern_Ireland", "Congo" in "DR_Congo".  Those
    # are different countries, so a national lookup has to stop here.
    if not allow_region:
        return None
    for key, pool in NAME_POOLS.items():
        if key in c or c in key:
            return pool
    best = None
    for rname, members in _REGION_MEMBERS.items():
        if rname not in NAME_POOLS:
            continue
        for m in members:
            if m == c:
                return NAME_POOLS[rname]
            if m in c and (best is None or len(m) > best[0]):
                best = (len(m), rname)
    if best is not None:
        return NAME_POOLS[best[1]]
    return None


def _rand_name(rng, pool=None):
    if pool:
        return rng.choice(pool)
    # No nationality pool: use invented filler, never a real star.  Falling
    # back to GENERIC_NAMES here gave any unmapped club a squad of Messi,
    # Salah and Ronaldo, which also implied the wrong nationality.
    return rng.choice(FILLER_NAMES)



def generate_squad(prefix: str, star: float, rng: RandomStream,
                   size: int = 25, country: str = "",
                   exclude: Optional[Iterable[str]] = None,
                   allow_region: bool = True) -> List[Player]:
    """Build a ``size``-player squad around ``star`` (0..1 strength).

    ``exclude`` holds names that are already used (e.g. the real players read
    from a roster row) so the filler never duplicates them -- the country name
    pool and the roster rows are drawn from the same list.
    """
    taken = {str(x) for x in exclude} if exclude else set()
    template = {
        "GK": max(2, size // 12), "CB": max(4, size // 6), "FB": max(4, size // 6),
        "DM": max(3, size // 8), "CM": max(4, size // 6), "AM": max(2, size // 8),
        "W": max(3, size // 8), "ST": max(2, size // 12),
    }
    players: List[Player] = []
    overall = 40.0 + star * 48.0
    pool = _pick_pool(country, allow_region=allow_region)
    # The template below allocates far more slots than ``size`` (11 slots need
    # 24 players), so pad against the *slot* count.  Padding against ``size``
    # used to exhaust a small pool and then emit the same name twice.
    need = max(size, sum(template.values())) + len(taken)
    if pool is not None and len(pool) < need:
        # Pad with invented names, never with stars from other nations.
        merged = list(pool)
        for name in FILLER_NAMES:
            if len(merged) >= need:
                break
            if name not in merged:
                merged.append(name)
        pool = tuple(merged)

    used = set(taken)
    for position, cnt in template.items():
        for i in range(cnt):
            attempts = 0
            while True:
                name = _rand_name(rng, pool)
                if name not in used:
                    break
                attempts += 1
                if attempts > 200:
                    # pool exhausted for this slot: use an invented name
                    # rather than repeating somebody already in the squad
                    name = _fresh_filler(rng, used)
                    break
            used.add(name)
            pos_overall = overall + (2.0 if position == "GK" else 0.0)
            if i >= cnt // 2 + 1:
                pos_overall -= 5.0
            p = make_player(name, position, pos_overall, rng)
            players.append(p)

    while len(players) < size:
        p = make_player(_fresh_filler(rng, used) if len(used) >= len(FILLER_NAMES)
                        else _rand_name(rng, pool),
                        "CM", overall - 6.0, rng)
        if p.name not in used:
            used.add(p.name)
            players.append(p)
    return players


def _fresh_filler(rng, used):
    """An invented name not already used (last-resort name source)."""
    spare = [n for n in FILLER_NAMES if n not in used]
    if spare:
        return rng.choice(spare)
    return "%s Jr" % rng.choice(list(used)[:1] if used else FILLER_NAMES)


def make_team(name: str, star: float = 0.6, style: str = "balanced",
              formation: Optional[str] = None, country: str = "International",
              home_strength: float = 0.55, manager: Optional[Manager] = None,
              seed: int = 1234, stadium: str = "") -> Team:
    """Convenience factory: a fully playable Team."""
    rng = RandomStream(seed)
    squad = generate_squad(name, star, rng, country=country)
    tactic = Tactic.from_style(style)
    if formation:
        tactic.set_formation(formation)
    mgr = manager or Manager(name="AI Coach")
    team = Team(
        name=name, country=country, squad=squad, tactic=tactic,
        style=style, manager=mgr, stadium_name=stadium or f"{name} Arena",
        home_strength=home_strength, reputation=star,
    )
    team.pick_xi()
    return team


# ---------------------------------------------------------------------------
#  Legacy roster conversion
# ---------------------------------------------------------------------------

def convert_roster_entry(name: str, rating: float, position: str,
                         rng: RandomStream, age: Optional[int] = None,
                         tier_label: Optional[str] = None) -> Player:
    """Convert a ``(name, rating)`` roster tuple into a full player.

    Always sets ``real_roster=True`` so the world audit can tell real
    players from synthetic ones.  The ``tier_label`` is forwarded to
    :func:`make_player` so the attribute vector reflects the
    free-text tier ("Good Striker" / "Defender" / etc.).
    """
    return make_player(name, position, float(rating), rng, age=age,
                       real_roster=True, tier_label=tier_label)


_LEGACY_POS = {
    "LB": "FB", "RB": "FB", "LWB": "FB", "RWB": "FB",
    "LM": "W", "RM": "W", "LW": "W", "RW": "W",
    "CF": "ST", "CAM": "AM", "CDM": "DM", "CB/RB": "CB",
}


def _normalize_position(position: str) -> str:
    p = str(position).upper().strip()
    if p in _LEGACY_POS:
        return _LEGACY_POS[p]
    if p not in A.POSITIONS:
        base = p.split(" ")[0].split("/")[0]
        if base in A.POSITIONS:
            return base
        return "CM"
    return p


def _coerce_row(row, default_tier: str = "Average",
                default_position: str = "CM",
                default_rating: float = 65.0) -> Optional[Tuple[str, str, str, float]]:
    """Coerce a single roster row into a canonical 4-tuple.

    Real-world rosters sometimes contain bare strings (a missing
    parens in the source, e.g. ``"Gabi Raikhy"`` instead of
    ``("Gabi Raikhy", "Average", "CM", 65)``).  We treat those as
    ``(name, default_tier, default_position, default_rating)``
    rather than crashing the load.

    Returns ``None`` for rows that can't be turned into a player
    (e.g. empty lists, None).
    """
    if row is None:
        return None
    if isinstance(row, str):
        name = row.strip()
        if not name:
            return None
        return (name, default_tier, default_position, default_rating)
    if isinstance(row, (list, tuple)):
        if len(row) == 0:
            return None
        if len(row) == 4:
            name, tier, pos, rating = row
            return (str(name).strip(),
                    str(tier).strip() or default_tier,
                    _normalize_position(str(pos)),
                    float(rating))
        if len(row) == 3:
            name, pos, rating = row
            return (str(name).strip(),
                    default_tier,
                    _normalize_position(str(pos)),
                    float(rating))
    return None


_POS_CODES = frozenset(A.POSITIONS) | {"GK", "CB", "FB", "RB", "LB", "DM", "CM",
                                      "AM", "W", "ST", "LW", "RW", "CF"}


def _is_placeholder_name(name: str, team_name: str) -> bool:
    """True for filler rows that aren't real players.

    Some hand-written roster entries were emitted with a position code
    (``"GK"``) or the club/country name itself (``"Aberdeen"``,
    ``"Iceland"``) in the name column.  Building those as players produced
    squads containing a goalkeeper called "GK" and four players all called
    "Aberdeen".  They are dropped so the team falls back to a properly
    named squad.
    """
    n = str(name).strip()
    if not n:
        return True
    if n.upper() in _POS_CODES:
        return True
    if team_name and n.casefold() == str(team_name).strip().casefold():
        return True
    return False


_ROMAN_SUFFIXES = frozenset({
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
})


def _roster_name_tokens(name: str):
    """Ordered accent-free tokens for a roster name.

    The hand-curated data appends a 2-3 letter team tag to some duplicated
    rows ("Johnathan Sabor BA", "Manissa AS"), so a trailing all-caps token
    of that length is dropped before comparison.  Roman numerals are kept:
    "Zsolt Szabo VI" and "Zsolt Szabo VII" are two different players.
    """
    folded = _uni.normalize("NFKD", str(name)).encode("ascii", "ignore")
    txt = folded.decode("ascii", "ignore")
    for ch in ".-'":
        txt = txt.replace(ch, " ")
    parts = [t for t in txt.split() if t]
    while (len(parts) > 1 and 2 <= len(parts[-1]) <= 3
           and parts[-1].isupper() and parts[-1] not in _ROMAN_SUFFIXES):
        parts.pop()
    return tuple(t.casefold() for t in parts)


def _same_roster_player(a: str, b: str) -> bool:
    """True when two roster names denote the same person.

    ``team_from_roster`` already collapsed exact-name duplicates, but the
    hand-curated data also enters the same player twice under a surname
    and a full name (Girona carried both "Stuani" and "Cristhian Stuani",
    so the same striker could be substituted on twice and appear twice in
    the player table).  Only two safe shapes are merged:

    * the same tokens in a different order ("Ali Rabiu" / "Rabiu Ali");
    * a name that is the trailing part of a longer one ("Stuani" /
      "Cristhian Stuani", "Hung Fai" / "Yapp Hung Fai").

    A shared *leading* token is not enough: "Carlos" and "Juan Carlos
    Obregon" are two different players, and so are "Michael Osei" and
    "Michael Osei Bonsu".
    """
    ta, tb = _roster_name_tokens(a), _roster_name_tokens(b)
    if not ta or not tb:
        return False
    if ta == tb or sorted(ta) == sorted(tb):
        return True
    short, long_ = (ta, tb) if len(ta) < len(tb) else (tb, ta)
    if len(short) >= len(long_):
        return False
    return long_[-len(short):] == short


def team_from_roster(team_name: str, rows: List[tuple],
                     style: str = "balanced", country: str = "",
                     home_strength: float = 0.55, seed: int = 99,
                     manager: Optional[Manager] = None,
                     national: bool = False) -> Team:
    """Build a Team from legacy roster rows.

    ``rows`` entries are ``(name, tier_or_position, position, rating)``
    (ROSTERS files) or ``(name, position, rating)`` (NBI_SQUADS files).
    Every player built from a row is tagged ``real_roster=True``.

    Duplicate names within the same team are collapsed: the
    highest-rated row wins, so the XI doesn't end up with two of
    the same player.  Cross-team duplicate names are allowed
    (loans, dual-registration).
    """
    rng = RandomStream(seed)
    squad: List[Player] = []
    # dedup by (name) within the team, keeping the higher rating
    seen: Dict[str, Player] = {}
    # Parallel view of the rows already kept so a surname-only row can be
    # matched against a later full-name row (and vice versa).
    kept: List[Tuple[Tuple[str, ...], float, str, str]] = []
    for raw in rows:
        coerced = _coerce_row(raw)
        if coerced is None:
            continue
        name, tier, pos, rating = coerced
        if _is_placeholder_name(name, team_name):
            continue
        if name in seen:
            # keep the higher-rated entry; only rebuild if this row
            # would actually be better
            if rating <= seen[name].attr("overall") if False else rating <= _rolled_overall(seen[name]):
                continue
            # rebuild with the better rating
            seen[name] = convert_roster_entry(name, rating, pos, rng,
                                              tier_label=tier)
            for j, (tok, rt, nm, kp) in enumerate(kept):
                if nm == name:
                    kept[j] = (tok, rating, nm, pos)
                    break
            continue
        dup = next((item for item in kept
                    if _same_roster_player(name, item[2])
                    and (item[3] == "GK") == (pos == "GK")), None)
        if dup is not None:
            dtok, drating, dname, dpos = dup
            # Prefer the higher-rated row.  On a tie keep the friendlier
            # (fuller) name so reports say "Cristhian Stuani", not "Stuani".
            better = rating > drating or (
                rating == drating and len(_roster_name_tokens(name)) > len(dtok))
            if not better:
                continue
            seen.pop(dname, None)
            kept.remove(dup)
        seen[name] = convert_roster_entry(name, rating, pos, rng,
                                          tier_label=tier)
        kept.append((_roster_name_tokens(name), rating, name, pos))
    squad = list(seen.values())

    if len(squad) < 11:
        # pass ``country`` so the filler respects this team's nationality, and
        # ``exclude`` so it can't re-draw a name already used by a real row.
        # National teams also opt out of the region fallback, which would
        # otherwise hand them another country's stars.
        filler = generate_squad(team_name, 0.5, rng, 11 - len(squad),
                                country=country,
                                exclude=[p.name for p in squad],
                                allow_region=not national)
        squad.extend(filler)

    tactic = Tactic.from_style(style)
    mgr = manager or Manager(name="AI Coach")
    team = Team(name=team_name, country=country, squad=squad, tactic=tactic,
                style=style, manager=mgr, home_strength=home_strength,
                stadium_name=f"{team_name} Arena")
    real_count = sum(1 for p in squad if getattr(p, "real_roster", False))
    setattr(team, "real_roster", real_count >= 11)
    setattr(team, "real_player_count", real_count)
    team.pick_xi()
    return team


def _rolled_overall(p: Player) -> float:
    """Best-effort *rating* read for a player that's already been
    built.  We don't store the source rating on the player object
    (only the rolled attribute vector), so we approximate it from
    :func:`Player.ability`.  Good enough for a same-team dedup
    comparison."""
    return p.ability()


# ---------------------------------------------------------------------------
#  Real-world data (world_cup.py + per-team roster_*.py files)
# ---------------------------------------------------------------------------

def make_team_at(name: str, rating: float, style: str = "balanced",
                 country: str = "International", seed: int = 1234,
                 manager: Optional[Manager] = None) -> Team:
    """Build a playable team whose squad is generated to average ``rating``.

    Used for real-world club databases that only carry a club rating
    (no per-player lists).  These squads are *synthetic*, so
    ``real_roster=False`` on the team.  Clubs with full rosters
    should use :func:`team_from_roster` instead.
    """
    rng = RandomStream(seed)
    overall = max(45.0, min(95.0, rating))
    squad = generate_squad(name, (overall - 40.0) / 48.0, rng, size=23)
    tactic = Tactic.from_style(style)
    mgr = manager or Manager(name="AI Coach")
    team = Team(name=name, country=country, squad=squad, tactic=tactic,
                style=style, manager=mgr, home_strength=0.55,
                stadium_name=f"{name} Arena")
    setattr(team, "real_roster", False)
    setattr(team, "real_player_count", 0)
    team.pick_xi()
    return team


def _read_source(path: str) -> str:
    """Read a roster source file, tolerating BOMs and legacy encodings.

    The hand-curated roster files in the wild are not all UTF-8: a number
    of them are Windows-1252 with accented names (``Örebro``, ``Šimek``).
    Reading those as UTF-8 used to mojibake every accented player name, so
    we try UTF-8 (BOM-tolerant) first and fall back to cp1252/latin-1.
    The parse only needs the literals, but the *names* matter to the world
    the user plays, so getting the encoding right matters too.
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _normalize_roster_dict(value):
    """Normalise a top-level constant into ``(rosters, ratings)``.

    Two shapes appear in real roster files:

    * flat   — ``{team: [(name, tier, pos, rating), ...]}``
    * nested — ``{team: {"rating": 78, "players"/"roster": [...]}}``

    Both are accepted; the outer dict's constant name is irrelevant
    (``ROSTERS``, ``ROSTERS_MLS``, ``CHAMPIONSHIP_ROSTER_1``, or one
    constant per league).  Returns ``None`` when the value isn't a roster
    mapping (e.g. the ``ROSTER_NAME_MAP`` player→club map, whose values
    are strings, or a league→rating dict).
    """
    if not isinstance(value, dict) or not value:
        return None
    rosters: Dict[str, List[tuple]] = {}
    ratings: Dict[str, float] = {}
    for key, entry in value.items():
        if not isinstance(key, str):
            return None
        rows = None
        rating = None
        if isinstance(entry, (list, tuple)):
            rows = entry
        elif isinstance(entry, dict):
            for rk in ("players", "roster", "squad", "squad_list"):
                if isinstance(entry.get(rk), (list, tuple)):
                    rows = entry[rk]
                    break
            for ck in ("rating", "overall_rating", "overall", "ovr"):
                cv = entry.get(ck)
                if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                    rating = float(cv)
                    break
        if rows is None:
            return None
        rows = list(rows)
        if rows:
            first = rows[0]
            ok = isinstance(first, str) or (
                isinstance(first, (list, tuple)) and first
                and isinstance(first[0], str))
            if not ok:
                return None
        rosters[key] = rows
        if rating is not None:
            ratings[key] = rating
    return rosters, ratings


def load_rosters_file(path: str) -> Dict[str, List[tuple]]:
    """Parse a ``roster_*.py`` file into a ``{team: [rows...]}`` dict.

    We AST-parse (never execute) so a malicious or broken file can't run
    code.  Empty dict on failure.

    The loader is deliberately name-agnostic: it walks every top-level
    assignment and merges any dict with the roster *shape* — flat
    ``{team: [rows]}`` or nested ``{team: {rating, players}}``.  That
    recovers files whose constant is named ``ROSTERS_MLS``,
    ``CHAMPIONSHIP_ROSTER_1``, ``SERIE_B_ROSTERS`` … or one constant per
    league, which the old ``ROSTERS``-only lookup silently dropped.
    """
    rosters, _, _ = load_rosters_file_ex(path)
    return rosters


def load_rosters_file_ex(path: str):
    """As :func:`load_rosters_file`, plus embeddings and provenance.

    Returns ``(rosters, ratings, sources)``:

    * ``ratings``  — club → the ``rating``/``overall_rating`` stored in
      nested roster files (empty when the file only carries player rows);
      the rating feeds ``Team.reputation`` in the world builder.
    * ``sources``  — club → the top-level constant it was read from.  For a
      file such as ``roster_africa.py`` that stores one constant per
      national league (``egyptian_premier_league`` …), the constant name
      is the only per-club country hint, so the league registry uses it to
      place those clubs in domestic divisions.
    """
    if not os.path.exists(path):
        return {}, {}, {}
    src = _read_source(path)
    try:
        tree = _ast.parse(src)
    except SyntaxError:
        return {}, {}, {}
    out: Dict[str, List[tuple]] = {}
    ratings: Dict[str, float] = {}
    sources: Dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, _ast.Assign):
            continue
        try:
            value = _ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            continue
        normalized = _normalize_roster_dict(value)
        if not normalized:
            continue
        chunk, chunk_ratings = normalized
        const = next((t.id for t in node.targets
                      if isinstance(t, _ast.Name)), "")
        for team, rows in chunk.items():
            if team in out:
                continue
            out[team] = list(rows)
            sources[team] = const
            if team in chunk_ratings:
                ratings[team] = chunk_ratings[team]
    return out, ratings, sources


def load_rosters_folder(folder: str) -> Dict[str, List[tuple]]:
    """Walk a folder for ``roster_*.py`` files and merge their contents.

    Returns ``{team: [rows...]}``.  Cross-file duplicate team names keep
    the first file's squad (files are processed in sorted order, so the
    result is deterministic).
    """
    merged, _, _, _ = load_rosters_folder_ex(folder)
    return merged


def load_rosters_folder_ex(folder: str):
    """As :func:`load_rosters_folder`, plus provenance, ratings and sources.

    Returns ``(rosters, origin, ratings, sources)``:

    * ``origin``  — club → basename of the roster file it was read from
      (``roster_bundesliga_1.py`` …).
    * ``ratings`` — club → embedded overall rating (when present).
    * ``sources`` — club → the top-level constant it was read from, which
      disambiguates clubs inside aggregate files such as
      ``roster_africa.py`` that pack one national league per constant.

    :mod:`football_sim.world.league_registry` combines these with the
    ``CLUB_LEAGUES_DB`` backbone to seat every club in its domestic league
    instead of one flat global division.
    """
    out: Dict[str, List[tuple]] = {}
    origin: Dict[str, str] = {}
    ratings: Dict[str, float] = {}
    sources: Dict[str, str] = {}
    if not os.path.isdir(folder):
        return out, origin, ratings, sources
    for fn in sorted(os.listdir(folder)):
        if not fn.lower().startswith("roster_") or not fn.endswith(".py"):
            continue
        path = os.path.join(folder, fn)
        chunk, chunk_ratings, chunk_sources = load_rosters_file_ex(path)
        for team, rows in chunk.items():
            if team in out:
                continue
            out[team] = rows
            origin[team] = fn
            sources[team] = chunk_sources.get(team, "")
            if team in chunk_ratings:
                ratings[team] = chunk_ratings[team]
    return out, origin, ratings, sources


def rosters_to_teams(rosters: Dict[str, List[tuple]],
                     style="balanced",
                     seed: int = 99) -> Dict[str, Team]:
    """Build a :class:`Team` for every team in the rosters dict.

    ``style`` is the tactical preset every club is built with.  It may be
    a single preset name (the neutral default) or an explicit list to
    cycle through.  The roster files carry no tactical data, so the
    neutral preset is the honest default -- the same one
    :func:`real_national_teams` and :func:`real_club_teams` already use.

    Previously this function ignored its own ``style`` argument and
    round-robined a fixed list of presets by *alphabetical* index, which
    handed real clubs arbitrary tactics unrelated to their identity (for
    example "Arsenal" sorted onto ``low_block`` -- a 5-4-1 parked bus --
    while Real Madrid landed on ``direct``).  Because the mapping is
    fixed, a given pairing then replayed the same tactical mismatch every
    match instead of being decided by the players.

    Real-roster markers are set on every team.  The :class:`WorldSim`
    audit will see these as named, sourced-from-real-data players.
    """
    out: Dict[str, Team] = {}
    styles = list(style) if isinstance(style, (list, tuple)) else [style]
    if not styles:
        styles = ["balanced"]
    for i, (name, rows) in enumerate(sorted(rosters.items())):
        out[name] = team_from_roster(
            name, rows, style=styles[i % len(styles)], seed=seed + i,
            country=name, national=is_national_team(name))
    return out


# Legacy entry point kept for back-compat with the world_cup.py path.
# If you have a single file with ``ALL_NATIONAL_ROSTERS`` /
# ``CLUB_LEAGUES_DB`` constants, this still works; the new
# per-team file format is exposed through ``load_rosters_file`` /
# ``load_rosters_folder`` above.
def load_world_cup_database(path: str) -> dict:
    """Parse the big ``world_cup.py`` data file (AST-only, never executes it).

    Also merges the ``EXTRA_LEAGUES_*`` satellite files sitting next to it.

    Returns ``{"nationals": {country: [(name, tier, pos, rating), ...]},
    "clubs": {league: {club: rating}}, "national_ratings": {country: rating}}``.
    """
    def _parse(dicts, fn: str) -> None:
        p = os.path.join(os.path.dirname(path), fn)
        if not os.path.exists(p):
            return
        with open(p, encoding="utf-8", errors="replace") as fh:
            tree = _ast.parse(fh.read())
        for node in tree.body:
            if not isinstance(node, _ast.Assign):
                continue
            for t in node.targets:
                if isinstance(t, _ast.Name) and t.id.startswith("EXTRA_LEAGUES_"):
                    val = _ast.literal_eval(node.value)
                    for league, series in val.items():
                        dicts[league] = dict(series)

    with open(path, encoding="utf-8", errors="replace") as fh:
        tree = _ast.parse(fh.read())

    def _find(name: str):
        for node in tree.body:
            if isinstance(node, _ast.Assign):
                for t in node.targets:
                    if isinstance(t, _ast.Name) and t.id == name:
                        return _ast.literal_eval(node.value)
        return None

    nationals = _find("ALL_NATIONAL_ROSTERS") or {}
    clubs = _find("CLUB_LEAGUES_DB") or {}
    nats = _find("NATIONAL_TEAMS_DB") or {}
    _parse(clubs, "world_leagues_europe.py")
    _parse(clubs, "world_leagues_world.py")
    return {"nationals": dict(nationals), "clubs": clubs,
            "national_ratings": dict(nats)}


def real_national_teams(database: dict, styles: Optional[List[str]] = None,
                        seed: int = 10) -> Dict[str, Team]:
    """One Team per real national squad (real player names & ratings)."""
    teams: Dict[str, Team] = {}
    styles = styles or ["balanced"]
    sorted_names = sorted(database["nationals"].keys())
    for i, country in enumerate(sorted_names):
        rows = database["nationals"][country]
        team = team_from_roster(
            country, rows, style=styles[i % len(styles)],
            country=country, seed=seed * 1000 + i)
        # National roster data labels every central midfielder "CM" and
        # never uses DM or AM.  The "balanced" preset's default 4-2-3-1
        # asks for two DM plus one AM, so ~28% of every national XI was
        # fielded out of position: a CM in a DM slot carries a CM's much
        # lower defensive_awareness/interceptions vector, and the whole
        # side leaked goals as a result.  When the squad has no natural
        # DM/AM, field a shape it can actually fill (4-3-3: 3 CM, 2 W,
        # 1 ST) instead of forcing players into roles they can't play.
        positions = {p.position for p in team.squad}
        if "DM" not in positions and "AM" not in positions:
            team.set_formation("4-3-3")
        teams[country] = team
    return teams


def real_club_teams(database: dict, styles: Optional[List[str]] = None,
                    seed: int = 20) -> Dict[str, Team]:
    """One Team per real club, generated to the club's rating.

    Clubs whose rating is in the database but whose per-player roster
    isn't get a synthetic squad sized to the club rating.  Clubs with
    a roster key in ``database['club_rosters']`` are built from the
    real roster instead.  All teams are tagged ``real_roster=True`` so
    the transfer market knows the source was real.
    """
    teams: Dict[str, Team] = {}
    styles = styles or ["balanced"]
    counter = 0
    club_rosters = database.get("club_rosters") or {}
    for league in sorted(database["clubs"].keys()):
        for club, rating in sorted(database["clubs"][league].items()):
            if club in club_rosters:
                teams[club] = team_from_roster(
                    club, club_rosters[club],
                    style=styles[counter % len(styles)],
                    country=league.split()[-1],
                    seed=seed * 10000 + counter)
            else:
                t = make_team_at(club, float(rating),
                                 style=styles[counter % len(styles)],
                                 country=league.split()[-1],
                                 seed=seed * 10000 + counter)
                setattr(t, "real_roster", True)
                setattr(t, "real_player_count", 0)
                teams[club] = t
            counter += 1
    return teams