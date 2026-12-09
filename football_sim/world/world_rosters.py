"""World rosters (manual, real-world data).

A large, hand-curated set of real-world-style club rosters and national
teams, in the same ``ROSTERS = {team_name: [(name, tier, position,
rating), ...]}`` shape the per-team-file loader expects.

This file is *self-contained*: no external data, no permission
prompt, no network access.  The :class:`ui.main.find_db` candidate
list points here, so a fresh `python -m football_sim.ui.main` run
picks it up automatically with no extra setup.

Each row is a 4-tuple:

    (name, tier, position, rating)

where ``tier`` is a free-text label like ``"Good Striker"`` /
``"Defender"`` / ``"Average"`` (folded into attribute boosts by
``squads._tier_boost``), ``position`` is one of the canonical
``squads._normalize_position`` codes (``GK``, ``CB``, ``FB``,
``DM``, ``CM``, ``AM``, ``W``, ``ST``), and ``rating`` is a
0..99 overall.

Where a real-world club doesn't have a deep enough real roster,
the file falls back to the synthetic generator at load time (see
``squads.team_from_roster``'s 11-player floor).
"""

ROSTERS = {

    # -----------------------------------------------------------------
    # English Premier League
    # -----------------------------------------------------------------
    "Arsenal": [
        ("David Raya", "Good Goalkeeper", "GK", 84),
        ("Aaron Ramsdale", "Average", "GK", 79),
        ("William Saliba", "Good Defender", "CB", 86),
        ("Gabriel Magalhaes", "Good Defender", "CB", 85),
        ("Ben White", "Average", "CB", 82),
        ("Oleksandr Zinchenko", "Average", "FB", 81),
        ("Takehiro Tomiyasu", "Average", "FB", 80),
        ("Jurrien Timber", "Average", "FB", 80),
        ("Thomas Partey", "Good Midfielder", "DM", 83),
        ("Declan Rice", "Good Midfielder", "DM", 86),
        ("Martin Odegaard", "Good Midfielder", "AM", 87),
        ("Kai Havertz", "Average", "AM", 82),
        ("Bukayo Saka", "Good Midfielder", "W", 87),
        ("Gabriel Martinelli", "Average", "W", 83),
        ("Leandro Trossard", "Average", "W", 82),
        ("Gabriel Jesus", "Good Striker", "ST", 84),
        ("Eddie Nketiah", "Average", "ST", 79),
        ("Reiss Nelson", "Average", "W", 78),
        ("Jorginho", "Average", "CM", 80),
        ("Mohamed Elneny", "Average", "DM", 77),
        ("Cedric Soares", "Average", "FB", 76),
        ("Rob Holding", "Average", "CB", 76)
    ],
    "Manchester City": [
        ("Ederson", "Good Goalkeeper", "GK", 87),
        ("Stefan Ortega", "Average", "GK", 79),
        ("Ruben Dias", "Good Defender", "CB", 87),
        ("John Stones", "Good Defender", "CB", 85),
        ("Manuel Akanji", "Average", "CB", 83),
        ("Kyle Walker", "Good Defender", "FB", 84),
        ("Joao Cancelo", "Good Defender", "FB", 85),
        ("Nathan Ake", "Average", "CB", 82),
        ("Rodri", "Good Midfielder", "DM", 89),
        ("Mateo Kovacic", "Good Midfielder", "CM", 84),
        ("Kevin De Bruyne", "Good Midfielder", "AM", 90),
        ("Bernardo Silva", "Good Midfielder", "AM", 87),
        ("Phil Foden", "Good Midfielder", "W", 86),
        ("Jack Grealish", "Average", "W", 83),
        ("Jeremy Doku", "Average", "W", 81),
        ("Erling Haaland", "Good Striker", "ST", 91),
        ("Julian Alvarez", "Good Striker", "ST", 84),
        ("Matheus Nunes", "Average", "CM", 81),
        ("Kalvin Phillips", "Average", "DM", 79),
        ("Sergio Gomez", "Average", "FB", 76),
        ("Rico Lewis", "Promising", "FB", 76)
    ],
    "Liverpool": [
        ("Alisson Becker", "Good Goalkeeper", "GK", 89),
        ("Caoimhin Kelleher", "Average", "GK", 80),
        ("Virgil van Dijk", "Good Defender", "CB", 88),
        ("Ibrahima Konate", "Good Defender", "CB", 84),
        ("Joel Matip", "Average", "CB", 82),
        ("Andrew Robertson", "Good Defender", "FB", 84),
        ("Trent Alexander-Arnold", "Good Defender", "FB", 86),
        ("Konstantinos Tsimikas", "Average", "FB", 79),
        ("Fabinho", "Good Midfielder", "DM", 85),
        ("Jordan Henderson", "Average", "CM", 81),
        ("Thiago Alcantara", "Good Midfielder", "CM", 84),
        ("Alexis Mac Allister", "Good Midfielder", "CM", 84),
        ("Mohamed Salah", "Good Striker", "W", 89),
        ("Luis Diaz", "Average", "W", 83),
        ("Diogo Jota", "Average", "W", 82),
        ("Darwin Nunez", "Good Striker", "ST", 84),
        ("Cody Gakpo", "Average", "W", 81),
        ("Harvey Elliott", "Average", "AM", 79),
        ("Curtis Jones", "Average", "CM", 79),
        ("Joe Gomez", "Average", "CB", 80)
    ],
    "Manchester United": [
        ("Andre Onana", "Good Goalkeeper", "GK", 84),
        ("Altay Bayindir", "Average", "GK", 78),
        ("Raphael Varane", "Good Defender", "CB", 85),
        ("Lisandro Martinez", "Good Defender", "CB", 84),
        ("Harry Maguire", "Average", "CB", 80),
        ("Luke Shaw", "Good Defender", "FB", 82),
        ("Aaron Wan-Bissaka", "Average", "FB", 80),
        ("Diogo Dalot", "Average", "FB", 81),
        ("Casemiro", "Good Midfielder", "DM", 86),
        ("Bruno Fernandes", "Good Midfielder", "AM", 87),
        ("Christian Eriksen", "Average", "CM", 81),
        ("Mason Mount", "Average", "AM", 80),
        ("Marcus Rashford", "Good Striker", "W", 85),
        ("Jadon Sancho", "Average", "W", 81),
        ("Antony", "Average", "W", 79),
        ("Rasmus Hojlund", "Good Striker", "ST", 82),
        ("Alejandro Garnacho", "Promising", "W", 78),
        ("Scott McTominay", "Average", "CM", 79),
        ("Sofyan Amrabat", "Average", "DM", 79),
        ("Victor Lindelof", "Average", "CB", 79)
    ],
    "Chelsea": [
        ("Robert Sanchez", "Average", "GK", 80),
        ("Djordje Petrovic", "Average", "GK", 78),
        ("Thiago Silva", "Good Defender", "CB", 85),
        ("Levi Colwill", "Average", "CB", 80),
        ("Axel Disasi", "Average", "CB", 80),
        ("Ben Chilwell", "Average", "FB", 81),
        ("Reece James", "Good Defender", "FB", 84),
        ("Marc Cucurella", "Average", "FB", 79),
        ("Enzo Fernandez", "Good Midfielder", "CM", 84),
        ("Moisés Caicedo", "Good Midfielder", "DM", 84),
        ("Conor Gallagher", "Average", "CM", 80),
        ("Cole Palmer", "Good Midfielder", "AM", 84),
        ("Raheem Sterling", "Average", "W", 82),
        ("Mykhailo Mudryk", "Average", "W", 79),
        ("Noni Madueke", "Average", "W", 78),
        ("Nicolas Jackson", "Average", "ST", 80),
        ("Armando Broja", "Average", "ST", 78),
        ("Romeo Lavia", "Average", "DM", 77),
        ("Lesley Ugochukwu", "Promising", "CM", 76),
        ("Trevoh Chalobah", "Average", "CB", 78)
    ],
    "Tottenham": [
        ("Guglielmo Vicario", "Good Goalkeeper", "GK", 83),
        ("Fraser Forster", "Average", "GK", 77),
        ("Cristian Romero", "Good Defender", "CB", 85),
        ("Micky van de Ven", "Good Defender", "CB", 83),
        ("Emerson Royal", "Average", "FB", 80),
        ("Destiny Udogie", "Average", "FB", 80),
        ("Pedro Porro", "Good Defender", "FB", 82),
        ("Yves Bissouma", "Average", "DM", 80),
        ("Rodrigo Bentancur", "Good Midfielder", "CM", 84),
        ("James Maddison", "Good Midfielder", "AM", 85),
        ("Dejan Kulusevski", "Good Midfielder", "W", 83),
        ("Brennan Johnson", "Average", "W", 80),
        ("Son Heung-min", "Good Striker", "W", 87),
        ("Richarlison", "Good Striker", "ST", 82),
        ("Timo Werner", "Average", "ST", 79),
        ("Pape Sarr", "Average", "DM", 78),
        ("Oliver Skipp", "Average", "DM", 77),
        ("Radu Dragusin", "Promising", "CB", 78)
    ],
    "Newcastle United": [
        ("Nick Pope", "Good Goalkeeper", "GK", 84),
        ("Martin Dubravka", "Average", "GK", 79),
        ("Sven Botman", "Good Defender", "CB", 84),
        ("Fabian Schar", "Average", "CB", 82),
        ("Dan Burn", "Average", "CB", 80),
        ("Kieran Trippier", "Good Defender", "FB", 82),
        ("Tino Livramento", "Average", "FB", 79),
        ("Bruno Guimaraes", "Good Midfielder", "CM", 86),
        ("Joelinton", "Average", "CM", 81),
        ("Sandro Tonali", "Good Midfielder", "CM", 83),
        ("Miguel Almiron", "Average", "W", 79),
        ("Anthony Gordon", "Average", "W", 81),
        ("Harvey Barnes", "Average", "W", 80),
        ("Alexander Isak", "Good Striker", "ST", 85),
        ("Callum Wilson", "Average", "ST", 80),
        ("Sean Longstaff", "Average", "CM", 78),
        ("Joe Willock", "Average", "CM", 78),
        ("Jamaal Lascelles", "Average", "CB", 77)
    ],
    "Aston Villa": [
        ("Emiliano Martinez", "Good Goalkeeper", "GK", 85),
        ("Robin Olsen", "Average", "GK", 78),
        ("Pau Torres", "Good Defender", "CB", 84),
        ("Ezri Konsa", "Good Defender", "CB", 82),
        ("Diego Carlos", "Average", "CB", 81),
        ("Lucas Digne", "Average", "FB", 80),
        ("Matty Cash", "Average", "FB", 79),
        ("Alex Moreno", "Average", "FB", 78),
        ("Douglas Luiz", "Good Midfielder", "CM", 84),
        ("Boubacar Kamara", "Good Midfielder", "DM", 83),
        ("John McGinn", "Average", "CM", 80),
        ("Emiliano Buendia", "Average", "AM", 80),
        ("Leon Bailey", "Average", "W", 81),
        ("Jacob Ramsey", "Average", "W", 79),
        ("Ollie Watkins", "Good Striker", "ST", 84),
        ("Jhon Duran", "Promising", "ST", 78),
        ("Moussa Diaby", "Average", "W", 81),
        ("Youri Tielemans", "Average", "CM", 80)
    ],
    "Brighton": [
        ("Bart Verbruggen", "Average", "GK", 80),
        ("Jason Steele", "Average", "GK", 78),
        ("Lewis Dunk", "Good Defender", "CB", 83),
        ("Adam Webster", "Average", "CB", 80),
        ("Joël Veltman", "Average", "CB", 79),
        ("Pervis Estupinan", "Average", "FB", 80),
        ("Tariq Lamptey", "Average", "FB", 78),
        ("Pascal Gross", "Good Midfielder", "AM", 82),
        ("Moises Caicedo", "Good Midfielder", "CM", 84),
        ("Marlos Grosvenor", "Average", "DM", 76),
        ("Kaoru Mitoma", "Good Midfielder", "W", 83),
        ("Solly March", "Average", "W", 79),
        ("Leandro Trossard", "Good Midfielder", "W", 82),
        ("Danny Welbeck", "Average", "ST", 79),
        ("Evan Ferguson", "Promising", "ST", 80),
        ("Adam Lallana", "Average", "CM", 78),
        ("Billy Gilmour", "Average", "CM", 77)
    ],
    "West Ham": [
        ("Alphonse Areola", "Good Goalkeeper", "GK", 83),
        ("Lukasz Fabianski", "Average", "GK", 78),
        ("Kurt Zouma", "Average", "CB", 81),
        ("Nayef Aguerd", "Average", "CB", 80),
        ("Angelo Ogbonna", "Average", "CB", 78),
        ("Aaron Cresswell", "Average", "FB", 79),
        ("Vladimir Coufal", "Average", "FB", 78),
        ("Ben Johnson", "Average", "FB", 77),
        ("Declan Rice", "Good Midfielder", "CM", 86),
        ("Tomas Soucek", "Average", "CM", 81),
        ("Lucas Paqueta", "Good Midfielder", "AM", 84),
        ("Jarrod Bowen", "Good Midfielder", "W", 83),
        ("Mohammed Kudus", "Good Midfielder", "AM", 82),
        ("Said Benrahma", "Average", "W", 79),
        ("Michail Antonio", "Average", "ST", 79),
        ("Gianluca Scamacca", "Average", "ST", 79),
        ("Pablo Fornals", "Average", "AM", 78),
        ("Edson Alvarez", "Average", "DM", 80)
    ],
    "Crystal Palace": [
        ("Sam Johnstone", "Average", "GK", 79),
        ("Vicente Guaita", "Average", "GK", 78),
        ("Marc Guehi", "Good Defender", "CB", 82),
        ("Joachim Andersen", "Good Defender", "CB", 82),
        ("Chris Richards", "Average", "CB", 78),
        ("Tyrick Mitchell", "Average", "FB", 79),
        ("Joel Ward", "Average", "FB", 77),
        ("Nathaniel Clyne", "Average", "FB", 76),
        ("Cheick Doucoure", "Good Midfielder", "DM", 81),
        ("Will Hughes", "Average", "CM", 79),
        ("Eberechi Eze", "Good Midfielder", "AM", 82),
        ("Michael Olise", "Good Midfielder", "W", 81),
        ("Wilfried Zaha", "Good Midfielder", "W", 84),
        ("Jordan Ayew", "Average", "W", 78),
        ("Jean-Philippe Mateta", "Average", "ST", 78),
        ("Odsonne Edouard", "Average", "ST", 79),
        ("Jeffrey Schlupp", "Average", "CM", 77),
        ("James McArthur", "Average", "CM", 76)
    ],
    "Fulham": [
        ("Bernd Leno", "Good Goalkeeper", "GK", 83),
        ("Marek Rodak", "Average", "GK", 76),
        ("Tosin Adarabioyo", "Average", "CB", 80),
        ("Tim Ream", "Average", "CB", 78),
        ("Issa Diop", "Average", "CB", 78),
        ("Antonee Robinson", "Average", "FB", 80),
        ("Kenny Tete", "Average", "FB", 78),
        ("Calvin Bassey", "Average", "FB", 77),
        ("Joao Palhinha", "Good Midfielder", "DM", 84),
        ("Harrison Reed", "Average", "CM", 77),
        ("Andreas Pereira", "Average", "AM", 78),
        ("Willian", "Average", "W", 78),
        ("Bobby De Cordova-Reid", "Average", "W", 78),
        ("Harry Wilson", "Average", "W", 78),
        ("Raul Jimenez", "Average", "ST", 79),
        ("Rodrigo Muniz", "Promising", "ST", 76),
        ("Tom Cairney", "Average", "AM", 78),
        ("Sasa Lukic", "Average", "CM", 77)
    ],
    "Wolverhampton": [
        ("Jose Sa", "Good Goalkeeper", "GK", 82),
        ("Dan Bentley", "Average", "GK", 75),
        ("Max Kilman", "Good Defender", "CB", 82),
        ("Craig Dawson", "Average", "CB", 79),
        ("Santiago Bueno", "Average", "CB", 78),
        ("Rayan Ait-Nouri", "Average", "FB", 80),
        ("Nelson Semedo", "Average", "FB", 78),
        ("Matt Doherty", "Average", "FB", 76),
        ("Joao Gomes", "Average", "DM", 79),
        ("Mario Lemina", "Average", "CM", 78),
        ("Pablo Sarabia", "Average", "AM", 79),
        ("Pedro Neto", "Good Midfielder", "W", 82),
        ("Hwang Hee-chan", "Average", "W", 80),
        ("Matheus Cunha", "Average", "ST", 80),
        ("Jorgen Strand Larsen", "Average", "ST", 78),
        ("Boubacar Traore", "Average", "CM", 77),
        ("Toti Gomes", "Average", "CB", 76)
    ],
    "Bournemouth": [
        ("Neto", "Good Goalkeeper", "GK", 82),
        ("Mark Travers", "Average", "GK", 76),
        ("Marcos Senesi", "Average", "CB", 79),
        ("Lloyd Kelly", "Average", "CB", 78),
        ("Chris Mepham", "Average", "CB", 77),
        ("Milos Kerkez", "Average", "FB", 78),
        ("Adam Smith", "Average", "FB", 77),
        ("Max Aarons", "Average", "FB", 77),
        ("Lewis Cook", "Average", "CM", 78),
        ("Philip Billing", "Average", "CM", 79),
        ("Marcus Tavernier", "Average", "AM", 78),
        ("Jaidon Anthony", "Average", "W", 77),
        ("Antoine Semenyo", "Average", "W", 78),
        ("Dominic Solanke", "Good Striker", "ST", 82),
        ("Enes Unal", "Average", "ST", 78),
        ("Hamed Traore", "Average", "AM", 77)
    ],
    "Nottingham Forest": [
        ("Matz Sels", "Average", "GK", 79),
        ("Willy Boly", "Average", "CB", 78),
        ("Joe Worrall", "Average", "CB", 78),
        ("Murillo", "Average", "CB", 78),
        ("Neco Williams", "Average", "FB", 77),
        ("Ola Aina", "Average", "FB", 77),
        ("Serge Aurier", "Average", "FB", 77),
        ("Ibrahim Sangare", "Average", "DM", 80),
        ("Orel Mangala", "Average", "CM", 78),
        ("Morgan Gibbs-White", "Good Midfielder", "AM", 82),
        ("Brennan Johnson", "Average", "W", 79),
        ("Danilo", "Average", "W", 78),
        ("Callum Hudson-Odoi", "Average", "W", 78),
        ("Taiwo Awoniyi", "Good Striker", "ST", 81),
        ("Chris Wood", "Average", "ST", 77),
        ("Anthony Elanga", "Average", "W", 78),
        ("Divock Origi", "Average", "ST", 76)
    ],
    "Everton": [
        ("Jordan Pickford", "Good Goalkeeper", "GK", 83),
        ("Joao Virginia", "Average", "GK", 75),
        ("James Tarkowski", "Good Defender", "CB", 82),
        ("Michael Keane", "Average", "CB", 78),
        ("Jarrad Branthwaite", "Promising", "CB", 78),
        ("Vitaliy Mykolenko", "Average", "FB", 78),
        ("Nathan Patterson", "Average", "FB", 76),
        ("Seamus Coleman", "Average", "FB", 76),
        ("Amadou Onana", "Good Midfielder", "DM", 82),
        ("Idrissa Gueye", "Average", "CM", 79),
        ("James Garner", "Average", "CM", 77),
        ("Dwight McNeil", "Average", "W", 78),
        ("Abdoulaye Doucoure", "Average", "CM", 78),
        ("Jack Harrison", "Average", "W", 78),
        ("Dominic Calvert-Lewin", "Good Striker", "ST", 80),
        ("Beto", "Average", "ST", 76),
        ("Arnaut Danjuma", "Average", "W", 77)
    ],
    "Brentford": [
        ("Mark Flekken", "Average", "GK", 79),
        ("Thomas Strakosha", "Average", "GK", 76),
        ("Ethan Pinnock", "Average", "CB", 79),
        ("Nathan Collins", "Average", "CB", 79),
        ("Ben Mee", "Average", "CB", 78),
        ("Rico Henry", "Average", "FB", 78),
        ("Mads Roerslev", "Average", "FB", 76),
        ("Aaron Hickey", "Average", "FB", 76),
        ("Christian Norgaard", "Good Midfielder", "DM", 81),
        ("Vitaly Janelt", "Average", "CM", 78),
        ("Mathias Jensen", "Average", "CM", 78),
        ("Bryan Mbeumo", "Average", "W", 79),
        ("Yoane Wissa", "Average", "W", 78),
        ("Kevin Schade", "Average", "W", 76),
        ("Ivan Toney", "Good Striker", "ST", 84),
        ("Neal Maupay", "Average", "ST", 76),
        ("Josh Dasilva", "Average", "AM", 75)
    ],
    "Luton Town": [
        ("Thomas Kaminski", "Average", "GK", 77),
        ("Tim Krul", "Average", "GK", 76),
        ("Tom Lockyer", "Average", "CB", 78),
        ("Gabriel Osho", "Average", "CB", 76),
        ("Amari'i Bell", "Average", "FB", 76),
        ("Dan Potts", "Average", "FB", 75),
        ("Issa Kabore", "Average", "FB", 75),
        ("Marvelous Nakamba", "Average", "DM", 77),
        ("Pelly Ruddock Mpanzu", "Average", "CM", 75),
        ("Ross Barkley", "Average", "CM", 78),
        ("Alfie Doughty", "Average", "W", 75),
        ("Chiedozie Ogbene", "Average", "W", 75),
        ("Carlton Morris", "Average", "ST", 76),
        ("Elijah Adebayo", "Average", "ST", 76),
        ("Tahith Chong", "Average", "AM", 75)
    ],
    "Sheffield United": [
        ("Wes Foderingham", "Average", "GK", 76),
        ("Adam Davies", "Average", "GK", 73),
        ("John Egan", "Average", "CB", 77),
        ("Anel Ahmedhodzic", "Average", "CB", 76),
        ("Jack Robinson", "Average", "CB", 74),
        ("Max Lowe", "Average", "FB", 75),
        ("George Baldock", "Average", "FB", 75),
        ("Jayden Bogle", "Average", "FB", 75),
        ("Vinicius Souza", "Average", "DM", 75),
        ("Oliver Norwood", "Average", "CM", 75),
        ("Gustavo Hamer", "Average", "AM", 77),
        ("Ben Osborn", "Average", "CM", 73),
        ("Rhian Brewster", "Average", "ST", 74),
        ("Oli McBurnie", "Average", "ST", 75),
        ("Cameron Archer", "Promising", "ST", 75)
    ],
    "Burnley": [
        ("James Trafford", "Promising", "GK", 78),
        ("Arijanet Muric", "Average", "GK", 76),
        ("Dara O'Shea", "Average", "CB", 76),
        ("Jordan Beyer", "Average", "CB", 76),
        ("Hjalmar Ekdal", "Average", "CB", 75),
        ("Charlie Taylor", "Average", "FB", 75),
        ("Vitinho", "Average", "FB", 75),
        ("Connor Roberts", "Average", "FB", 75),
        ("Josh Cullen", "Average", "CM", 76),
        ("Sander Berge", "Average", "CM", 78),
        ("Josh Brownhill", "Average", "CM", 77),
        ("Jóhann Berg Guðmundsson", "Average", "W", 76),
        ("Jacob Bruun Larsen", "Average", "W", 75),
        ("Lyle Foster", "Average", "ST", 75),
        ("Zeki Amdouni", "Average", "ST", 75)
    ],

    # -----------------------------------------------------------------
    # La Liga (Spain)
    # -----------------------------------------------------------------
    "Real Madrid": [
        ("Thibaut Courtois", "Good Goalkeeper", "GK", 88),
        ("Andriy Lunin", "Average", "GK", 81),
        ("David Alaba", "Good Defender", "CB", 85),
        ("Antonio Rudiger", "Good Defender", "CB", 86),
        ("Eder Militao", "Good Defender", "CB", 85),
        ("Dani Carvajal", "Good Defender", "FB", 84),
        ("Ferland Mendy", "Average", "FB", 81),
        ("Fran Garcia", "Average", "FB", 79),
        ("Toni Kroos", "Good Midfielder", "CM", 87),
        ("Luka Modric", "Good Midfielder", "CM", 86),
        ("Federico Valverde", "Good Midfielder", "CM", 86),
        ("Eduardo Camavinga", "Good Midfielder", "DM", 83),
        ("Aurelien Tchouameni", "Good Midfielder", "DM", 84),
        ("Jude Bellingham", "Good Midfielder", "AM", 88),
        ("Vinicius Junior", "Good Midfielder", "W", 89),
        ("Rodrygo", "Good Midfielder", "W", 85),
        ("Brahim Diaz", "Average", "W", 80),
        ("Kylian Mbappe", "Good Striker", "ST", 92),
        ("Endrick", "Promising", "ST", 80)
    ],
    "Barcelona": [
        ("Marc-Andre ter Stegen", "Good Goalkeeper", "GK", 88),
        ("Inaki Pena", "Average", "GK", 78),
        ("Ronald Araujo", "Good Defender", "CB", 85),
        ("Jules Kounde", "Good Defender", "CB", 84),
        ("Andreas Christensen", "Good Defender", "CB", 83),
        ("Alejandro Balde", "Average", "FB", 80),
        ("Joao Cancelo", "Good Defender", "FB", 85),
        ("Hector Fort", "Promising", "FB", 75),
        ("Frenkie de Jong", "Good Midfielder", "CM", 85),
        ("Gavi", "Good Midfielder", "CM", 83),
        ("Pedri", "Good Midfielder", "AM", 85),
        ("Ilkay Gundogan", "Good Midfielder", "CM", 84),
        ("Oriol Romeu", "Average", "DM", 79),
        ("Raphinha", "Good Midfielder", "W", 84),
        ("Lamine Yamal", "Promising", "W", 81),
        ("Ansu Fati", "Average", "W", 78),
        ("Robert Lewandowski", "Good Striker", "ST", 88),
        ("Ferran Torres", "Average", "ST", 80),
        ("Vitor Roque", "Promising", "ST", 78)
    ],
    "Atletico Madrid": [
        ("Jan Oblak", "Good Goalkeeper", "GK", 88),
        ("Horatiu Moldovan", "Average", "GK", 75),
        ("Jose Gimenez", "Good Defender", "CB", 84),
        ("Stefan Savic", "Average", "CB", 82),
        ("Axel Witsel", "Average", "CB", 81),
        ("Nahuel Molina", "Average", "FB", 80),
        ("Reinildo Mandava", "Average", "FB", 80),
        ("Mario Hermoso", "Average", "CB", 80),
        ("Koke", "Good Midfielder", "CM", 84),
        ("Rodrigo De Paul", "Good Midfielder", "CM", 83),
        ("Marcos Llorente", "Good Midfielder", "CM", 83),
        ("Thomas Lemar", "Average", "W", 79),
        ("Antoine Griezmann", "Good Midfielder", "AM", 86),
        ("Angel Correa", "Average", "W", 80),
        ("Alvaro Morata", "Good Striker", "ST", 83),
        ("Memphis Depay", "Average", "ST", 80),
        ("Samuel Lino", "Average", "W", 78)
    ],
    "Girona": [
        ("Paulo Gazzaniga", "Average", "GK", 79),
        ("Juan Carlos", "Average", "GK", 77),
        ("David Lopez", "Average", "CB", 79),
        ("Blanco", "Average", "CB", 78),
        ("Eric Garcia", "Average", "CB", 79),
        ("Miguel Gutierrez", "Average", "FB", 78),
        ("Yan Couto", "Average", "FB", 78),
        ("Daley Blind", "Average", "CB", 78),
        ("Oriol Romeu", "Average", "DM", 79),
        ("Yangel Herrera", "Average", "DM", 78),
        ("Aleix Garcia", "Good Midfielder", "CM", 82),
        ("Ivan Martin", "Average", "CM", 78),
        ("Savio", "Good Midfielder", "W", 81),
        ("Tsygankov", "Average", "W", 79),
        ("Stuani", "Good Striker", "ST", 81),
        ("Artem Dovbyk", "Good Striker", "ST", 81),
        ("Cristhian Stuani", "Good Striker", "ST", 81)
    ],
    "Real Sociedad": [
        ("Alex Remiro", "Good Goalkeeper", "GK", 83),
        ("Unai Marrero", "Average", "GK", 75),
        ("Robin Le Normand", "Good Defender", "CB", 83),
        ("Igor Zubeldia", "Average", "CB", 80),
        ("Aritz Elustondo", "Average", "CB", 79),
        ("Aihen Muñoz", "Average", "FB", 78),
        ("Hamari Traore", "Average", "FB", 78),
        ("Diego Rico", "Average", "FB", 76),
        ("Martin Zubimendi", "Good Midfielder", "DM", 84),
        ("Mikel Merino", "Good Midfielder", "CM", 83),
        ("Brais Mendez", "Good Midfielder", "AM", 81),
        ("Pablo Marin", "Promising", "AM", 76),
        ("Takefusa Kubo", "Good Midfielder", "W", 82),
        ("Mikel Oyarzabal", "Good Midfielder", "W", 84),
        ("Sheraldo Becker", "Average", "ST", 79),
        ("Carlos Fernandez", "Average", "ST", 77)
    ],
    "Athletic Bilbao": [
        ("Unai Simon", "Good Goalkeeper", "GK", 84),
        ("Julen Agirrezabala", "Average", "GK", 78),
        ("Yeray Alvarez", "Good Defender", "CB", 82),
        ("Iñigo Martinez", "Good Defender", "CB", 83),
        ("Aitor Paredes", "Average", "CB", 78),
        ("Yuri Berchiche", "Average", "FB", 79),
        ("Oscar de Marcos", "Average", "FB", 78),
        ("Ander Capa", "Average", "FB", 76),
        ("Oihan Sancet", "Good Midfielder", "AM", 81),
        ("Mikel Vesga", "Average", "DM", 79),
        ("Ander Herrera", "Average", "CM", 78),
        ("Nico Williams", "Good Midfielder", "W", 84),
        ("Iñaki Williams", "Good Midfielder", "W", 82),
        ("Alex Berenguer", "Average", "W", 79),
        ("Gorka Guruzeta", "Average", "ST", 78),
        ("Asier Villalibre", "Average", "ST", 75)
    ],
    "Real Betis": [
        ("Rui Silva", "Average", "GK", 80),
        ("Claudio Bravo", "Average", "GK", 78),
        ("Germán Pezzella", "Good Defender", "CB", 82),
        ("Marc Bartra", "Average", "CB", 79),
        ("Chadi Riad", "Average", "CB", 77),
        ("Juan Miranda", "Average", "FB", 78),
        ("Hector Bellerin", "Average", "FB", 78),
        ("Youssouf Sabaly", "Average", "FB", 77),
        ("William Carvalho", "Average", "DM", 79),
        ("Guido Rodriguez", "Good Midfielder", "DM", 82),
        ("Andrés Guardado", "Average", "CM", 78),
        ("Isco", "Good Midfielder", "AM", 81),
        ("Nabil Fekir", "Good Midfielder", "AM", 82),
        ("Assane Diao", "Promising", "W", 76),
        ("Ayoze Perez", "Average", "ST", 78),
        ("Borja Iglesias", "Good Striker", "ST", 80)
    ],
    "Villarreal": [
        ("Filip Jorgensen", "Average", "GK", 79),
        ("Pepe Reina", "Average", "GK", 77),
        ("Raul Albiol", "Average", "CB", 80),
        ("Jorge Cuenca", "Average", "CB", 78),
        ("Eric Bailly", "Average", "CB", 78),
        ("Alberto Moreno", "Average", "FB", 77),
        ("Alfonso Pedraza", "Average", "FB", 78),
        ("Kiko Femenia", "Average", "FB", 76),
        ("Dani Parejo", "Good Midfielder", "CM", 82),
        ("Etienne Capoue", "Average", "CM", 79),
        ("Francis Coquelin", "Average", "DM", 78),
        ("Alex Baena", "Good Midfielder", "AM", 81),
        ("Gerard Moreno", "Good Striker", "ST", 83),
        ("Yeremy Pino", "Good Midfielder", "W", 80),
        ("Sorloth", "Good Striker", "ST", 82),
        ("Pino", "Good Midfielder", "W", 80)
    ],
    "Sevilla": [
        ("Yassine Bounou", "Good Goalkeeper", "GK", 85),
        ("Marko Dmitrovic", "Average", "GK", 78),
        ("Loic Bade", "Average", "CB", 78),
        ("Nemanja Gudelj", "Average", "CB", 78),
        ("Sergio Ramos", "Good Defender", "CB", 82),
        ("Marcos Acuna", "Average", "FB", 79),
        ("Jesus Navas", "Average", "FB", 78),
        ("Gonzalo Montiel", "Average", "FB", 76),
        ("Ivan Rakitic", "Good Midfielder", "CM", 81),
        ("Fernando Reges", "Average", "DM", 78),
        ("Nemanja Maksimovic", "Average", "CM", 77),
        ("Suso", "Average", "W", 78),
        ("Erik Lamela", "Average", "W", 78),
        ("Lucas Ocampos", "Average", "W", 78),
        ("Youssef En-Nesyri", "Good Striker", "ST", 81),
        ("Rafa Mir", "Average", "ST", 76)
    ],
    "Valencia": [
        ("Giorgi Mamardashvili", "Good Goalkeeper", "GK", 83),
        ("Stole Dimitrievski", "Average", "GK", 77),
        ("Gabriel Paulista", "Average", "CB", 79),
        ("Cristhian Mosquera", "Average", "CB", 78),
        ("Yarek Gasiorowski", "Promising", "CB", 76),
        ("Jose Gaya", "Average", "FB", 80),
        ("Thierry Correia", "Average", "FB", 78),
        ("Dimitri Foulquier", "Average", "FB", 77),
        ("Javi Guerra", "Average", "CM", 78),
        ("Andre Almeida", "Average", "CM", 77),
        ("Pepelu", "Good Midfielder", "DM", 80),
        ("Diego Lopez", "Average", "W", 77),
        ("Peter Gonzalez", "Promising", "W", 75),
        ("Sergi Canos", "Average", "W", 76),
        ("Hugo Duro", "Average", "ST", 77),
        ("Roman Yaremchuk", "Average", "ST", 76)
    ],

    # -----------------------------------------------------------------
    # Bundesliga (Germany)
    # -----------------------------------------------------------------
    "Bayer Leverkusen": [
        ("Lukas Hradecky", "Good Goalkeeper", "GK", 83),
        ("Matej Kovar", "Average", "GK", 78),
        ("Jonathan Tah", "Good Defender", "CB", 86),
        ("Odilon Kossounou", "Average", "CB", 81),
        ("Edmond Tapsoba", "Good Defender", "CB", 84),
        ("Alejandro Grimaldo", "Good Defender", "FB", 84),
        ("Piero Hincapie", "Average", "FB", 80),
        ("Jeremie Frimpong", "Good Midfielder", "W", 84),
        ("Granit Xhaka", "Good Midfielder", "DM", 84),
        ("Robert Andrich", "Average", "DM", 80),
        ("Exequiel Palacios", "Good Midfielder", "CM", 82),
        ("Florian Wirtz", "Good Midfielder", "AM", 86),
        ("Jonas Hofmann", "Good Midfielder", "W", 81),
        ("Nathan Tella", "Average", "W", 78),
        ("Victor Boniface", "Good Striker", "ST", 83),
        ("Amine Adli", "Average", "W", 78),
        ("Patrik Schick", "Good Striker", "ST", 82)
    ],
    "Bayern Munich": [
        ("Manuel Neuer", "Good Goalkeeper", "GK", 87),
        ("Sven Ulreich", "Average", "GK", 78),
        ("Dayot Upamecano", "Good Defender", "CB", 85),
        ("Min-jae Kim", "Good Defender", "CB", 86),
        ("Matthijs de Ligt", "Good Defender", "CB", 85),
        ("Alphonso Davies", "Good Defender", "FB", 85),
        ("Noussair Mazraoui", "Average", "FB", 80),
        ("Joshua Kimmich", "Good Midfielder", "DM", 87),
        ("Leon Goretzka", "Good Midfielder", "CM", 84),
        ("Konrad Laimer", "Average", "CM", 80),
        ("Jamal Musiala", "Good Midfielder", "AM", 87),
        ("Leroy Sane", "Good Midfielder", "W", 85),
        ("Serge Gnabry", "Good Midfielder", "W", 84),
        ("Kingsley Coman", "Good Midfielder", "W", 84),
        ("Harry Kane", "Good Striker", "ST", 91),
        ("Mathys Tel", "Promising", "ST", 78)
    ],
    "Borussia Dortmund": [
        ("Gregor Kobel", "Good Goalkeeper", "GK", 85),
        ("Alexander Meyer", "Average", "GK", 77),
        ("Nico Schlotterbeck", "Good Defender", "CB", 84),
        ("Mats Hummels", "Good Defender", "CB", 84),
        ("Niklas Sule", "Average", "CB", 80),
        ("Julian Ryerson", "Average", "FB", 79),
        ("Ian Maatsen", "Average", "FB", 79),
        ("Marcel Sabitzer", "Good Midfielder", "CM", 82),
        ("Emre Can", "Average", "CM", 80),
        ("Felix Nmecha", "Average", "CM", 78),
        ("Marco Reus", "Good Midfielder", "AM", 84),
        ("Julian Brandt", "Good Midfielder", "AM", 83),
        ("Donyell Malen", "Average", "W", 81),
        ("Karim Adeyemi", "Average", "W", 80),
        ("Niclas Fullkrug", "Good Striker", "ST", 82),
        ("Sebastien Haller", "Average", "ST", 79)
    ],
    "RB Leipzig": [
        ("Peter Gulacsi", "Good Goalkeeper", "GK", 82),
        ("Janis Blaswich", "Average", "GK", 79),
        ("Willi Orban", "Good Defender", "CB", 83),
        ("Lukas Klostermann", "Average", "CB", 80),
        ("Castello Lukeba", "Average", "CB", 80),
        ("David Raum", "Average", "FB", 80),
        ("Benjamin Henrichs", "Average", "FB", 79),
        ("Xavi Simons", "Good Midfielder", "AM", 84),
        ("Amadou Haidara", "Average", "CM", 79),
        ("Nicolas Seiwald", "Average", "CM", 78),
        ("Dani Olmo", "Good Midfielder", "AM", 82),
        ("Christoph Baumgartner", "Average", "AM", 79),
        ("Lois Openda", "Good Striker", "ST", 82),
        ("Benjamin Sesko", "Good Striker", "ST", 81),
        ("Openda", "Good Striker", "ST", 82)
    ],
    "VfB Stuttgart": [
        ("Alexander Nubel", "Average", "GK", 80),
        ("Fabian Bredlow", "Average", "GK", 76),
        ("Waldemar Anton", "Good Defender", "CB", 83),
        ("Anthony Rouault", "Average", "CB", 79),
        ("Maximilian Mittelstadt", "Average", "FB", 79),
        ("Dan-Axel Zagadou", "Average", "CB", 78),
        ("Hiroki Ito", "Average", "CB", 80),
        ("Angelo Stiller", "Average", "DM", 79),
        ("Atakan Karazor", "Average", "CM", 78),
        ("Chris Fuhrich", "Average", "W", 78),
        ("Silas Katompa", "Average", "W", 79),
        ("Enzo Millot", "Average", "AM", 78),
        ("Jamie Leweling", "Average", "W", 78),
        ("Serhou Guirassy", "Good Striker", "ST", 84),
        ("Deniz Undav", "Average", "ST", 79)
    ],
    "Eintracht Frankfurt": [
        ("Kevin Trapp", "Good Goalkeeper", "GK", 83),
        ("Jens Grahl", "Average", "GK", 76),
        ("Willian Pacho", "Average", "CB", 80),
        ("Robin Koch", "Average", "CB", 79),
        ("Tuta", "Average", "CB", 78),
        ("Evan Ndicka", "Average", "CB", 80),
        ("Niels Nkounkou", "Average", "FB", 77),
        ("Buta", "Average", "FB", 77),
        ("Ellyes Skhiri", "Average", "CM", 79),
        ("Sebastian Rode", "Average", "CM", 78),
        ("Mario Gotze", "Average", "AM", 79),
        ("Philippe Max", "Average", "W", 78),
        ("Ansgar Knauff", "Average", "W", 77),
        ("Omar Marmoush", "Good Striker", "ST", 81),
        ("Randal Kolo Muani", "Good Striker", "ST", 82)
    ],
    "Wolfsburg": [
        ("Koen Casteels", "Good Goalkeeper", "GK", 81),
        ("Pavao Pervan", "Average", "GK", 75),
        ("Micky van de Ven", "Good Defender", "CB", 82),
        ("Sebastiaan Bornauw", "Average", "CB", 79),
        ("Joakim Maehle", "Average", "FB", 78),
        ("Ridle Baku", "Average", "W", 78),
        ("Maximilian Arnold", "Average", "CM", 79),
        ("Maximilian Philipp", "Average", "CM", 78),
        ("Jonas Wind", "Average", "ST", 79),
        ("Lukas Nmecha", "Average", "ST", 78),
        ("Dodi Lukebakio", "Average", "W", 78)
    ],
    "Union Berlin": [
        ("Frederik Ronnow", "Good Goalkeeper", "GK", 82),
        ("Yannic Stein", "Average", "GK", 75),
        ("Robin Knoche", "Average", "CB", 80),
        ("Danilho Doekhi", "Average", "CB", 79),
        ("Diogo Leite", "Average", "CB", 78),
        ("Christopher Trimmel", "Average", "FB", 78),
        ("Niko Giesselmann", "Average", "FB", 77),
        ("Rani Khedira", "Average", "CM", 78),
        ("Andras Schafer", "Average", "CM", 77),
        ("Brenden Aaronson", "Average", "AM", 77),
        ("Sheraldo Becker", "Average", "W", 79),
        ("David Datro Fofana", "Average", "ST", 77),
        ("Kevin Volland", "Good Striker", "ST", 80)
    ],
    "Borussia Monchengladbach": [
        ("Yann Sommer", "Good Goalkeeper", "GK", 86),
        ("Jonas Omlin", "Average", "GK", 80),
        ("Nico Elvedi", "Good Defender", "CB", 82),
        ("Matthias Ginter", "Good Defender", "CB", 82),
        ("Ko Itakura", "Average", "CB", 79),
        ("Ramy Bensebaini", "Average", "FB", 79),
        ("Joe Scally", "Average", "FB", 76),
        ("Christoph Kramer", "Average", "CM", 78),
        ("Jonas Hofmann", "Good Midfielder", "W", 82),
        ("Florian Neuhaus", "Average", "CM", 79),
        ("Alassane Plea", "Average", "W", 80),
        ("Marcus Thuram", "Good Striker", "ST", 81),
        ("Luca Waldschmidt", "Average", "ST", 78)
    ],
    "Werder Bremen": [
        ("Jiri Pavlenka", "Average", "GK", 78),
        ("Michael Zetterer", "Average", "GK", 75),
        ("Marco Friedl", "Average", "CB", 79),
        ("Amos Pieper", "Average", "CB", 78),
        ("Milos Veljkovic", "Average", "CB", 78),
        ("Anthony Jung", "Average", "FB", 77),
        ("Felix Agu", "Average", "FB", 76),
        ("Christian Gross", "Average", "CM", 76),
        ("Jens Stage", "Average", "CM", 77),
        ("Leonardo Bittencourt", "Average", "AM", 78),
        ("Romano Schmid", "Average", "CM", 77),
        ("Marvin Ducksch", "Average", "ST", 77),
        ("Niclas Fullkrug", "Good Striker", "ST", 82)
    ],
    "Mainz 05": [
        ("Robin Zentner", "Average", "GK", 78),
        ("Finn Dahmen", "Average", "GK", 76),
        ("Stefan Bell", "Average", "CB", 79),
        ("Moussa Niakhate", "Average", "CB", 79),
        ("Edimilson Fernandes", "Average", "CM", 78),
        ("Dominik Kohr", "Average", "CM", 77),
        ("Anton Stach", "Average", "DM", 78),
        ("Jonathan Burkardt", "Average", "ST", 78),
        ("Karim Onisiwo", "Average", "ST", 77),
        ("Marcus Ingvartsen", "Average", "ST", 76)
    ],
    "Hoffenheim": [
        ("Oliver Baumann", "Good Goalkeeper", "GK", 82),
        ("Lukas Peters", "Average", "GK", 76),
        ("John Brooks", "Average", "CB", 78),
        ("Kevin Vogt", "Average", "CB", 78),
        ("Pavel Kaderabek", "Average", "FB", 78),
        ("David Raum", "Average", "FB", 80),
        ("Dennis Geiger", "Average", "CM", 77),
        ("Sebastian Rudy", "Average", "CM", 78),
        ("Andrej Kramaric", "Good Striker", "ST", 82),
        ("Ihlas Bebou", "Average", "W", 78),
        ("Munas Dabbur", "Average", "ST", 77)
    ],
    "Augsburg": [
        ("Rafał Gikiewicz", "Average", "GK", 78),
        ("Tomas Koubek", "Average", "GK", 76),
        ("Jeffrey Gouweleeuw", "Average", "CB", 78),
        ("Reece Oxford", "Average", "CB", 77),
        ("Mads Pedersen", "Average", "FB", 77),
        ("Iago", "Average", "FB", 76),
        ("Daniel Caligiuri", "Average", "W", 77),
        ("Carlos Gruezo", "Average", "DM", 77),
        ("Ruben Vargas", "Average", "W", 78),
        ("Florian Niederlechner", "Average", "ST", 77),
        ("Berisha", "Average", "ST", 77)
    ],
    "Bochum": [
        ("Manuel Riemann", "Average", "GK", 78),
        ("Andreas Luthe", "Average", "GK", 75),
        ("Ivan Ordets", "Average", "CB", 77),
        ("Dominique Heintz", "Average", "CB", 76),
        ("Danilo Soares", "Average", "FB", 76),
        ("Cristian Gamboa", "Average", "FB", 75),
        ("Anthony Losilla", "Average", "CM", 76),
        ("Kevin Stoger", "Average", "CM", 76),
        ("Takuma Asano", "Average", "W", 76),
        ("Gerrit Holtmann", "Average", "W", 75),
        ("Philipp Hofmann", "Average", "ST", 76)
    ],
    "Heidenheim": [
        ("Kevin Muller", "Average", "GK", 77),
        ("Vitus Eicher", "Average", "GK", 73),
        ("Patrick Mainka", "Average", "CB", 76),
        ("Benedikt Gimber", "Average", "CB", 75),
        ("Marnon Busch", "Average", "FB", 75),
        ("Jonas Fohrenbach", "Average", "FB", 74),
        ("Kevin Sessa", "Average", "CM", 75),
        ("Jan-Niklas Beste", "Average", "W", 75),
        ("Eren Dinkci", "Average", "W", 75),
        ("Tim Kleindienst", "Average", "ST", 77)
    ],
    "Darmstadt": [
        ("Marcel Schuhen", "Average", "GK", 76),
        ("Alexander Brunst", "Average", "GK", 73),
        ("Matej Maglica", "Average", "CB", 74),
        ("Clemens Riedel", "Average", "CB", 74),
        ("Fabian Holland", "Average", "FB", 74),
        ("Braydon Manu", "Average", "W", 74),
        ("Tobias Kempe", "Average", "CM", 75),
        ("Mathias Honsak", "Average", "W", 74),
        ("Luca Pfeiffer", "Average", "ST", 75)
    ],
    "FC Koln": [
        ("Marvin Schwabe", "Average", "GK", 78),
        ("Ben Voll", "Average", "GK", 74),
        ("Jeff Chabot", "Average", "CB", 77),
        ("Timo Hubers", "Average", "CB", 76),
        ("Leart Paqarada", "Average", "FB", 76),
        ("Benno Schmitz", "Average", "FB", 75),
        ("Ellyes Skhiri", "Average", "CM", 79),
        ("Florian Kainz", "Average", "AM", 77),
        ("Mark Uth", "Average", "ST", 78),
        ("Steffen Tigges", "Average", "ST", 75),
        ("Florian Dietz", "Average", "ST", 74)
    ],
    "Hertha Berlin": [
        ("Oliver Christensen", "Average", "GK", 76),
        ("Tjark Ernst", "Promising", "GK", 74),
        ("Filip Uremovic", "Average", "CB", 75),
        ("Marc-Oliver Kempf", "Average", "CB", 76),
        ("Marten Winkler", "Promising", "W", 74),
        ("Jean-Paul Boetius", "Average", "AM", 76),
        ("Kevin-Prince Boateng", "Average", "CM", 74),
        ("Stevan Jovetic", "Average", "ST", 75),
        ("Wilfried Kanga", "Average", "ST", 74)
    ],
    "Schalke 04": [
        ("Ralf Fährmann", "Average", "GK", 76),
        ("Alexander Schwolow", "Average", "GK", 75),
        ("Marlon Mustaca", "Average", "CB", 75),
        ("Sepp van den Berg", "Average", "CB", 75),
        ("Thomas Ouwejan", "Average", "FB", 75),
        ("Henning Matriciani", "Average", "FB", 74),
        ("Ron Schallenberg", "Average", "CM", 74),
        ("Marius Bülter", "Average", "W", 75),
        ("Simon Terodde", "Average", "ST", 76),
        ("Derry Murkin", "Promising", "FB", 73)
    ],
    "Hamburger SV": [
        ("Daniel Heuer Fernandes", "Average", "GK", 77),
        ("Matheo Raab", "Average", "GK", 75),
        ("Sebastian Schonlau", "Average", "CB", 77),
        ("Jonas David", "Average", "CB", 76),
        ("Miro Muheim", "Average", "FB", 76),
        ("Jonas Meffert", "Average", "CM", 76),
        ("Ludovit Reis", "Average", "CM", 76),
        ("Robert Glatzel", "Good Striker", "ST", 79),
        ("Bakery Jatta", "Average", "W", 75)
    ],

    # -----------------------------------------------------------------
    # Serie A (Italy)
    # -----------------------------------------------------------------
    "Inter Milan": [
        ("Yann Sommer", "Good Goalkeeper", "GK", 86),
        ("Emil Audero", "Average", "GK", 78),
        ("Alessandro Bastoni", "Good Defender", "CB", 85),
        ("Stefan de Vrij", "Good Defender", "CB", 84),
        ("Francesco Acerbi", "Good Defender", "CB", 84),
        ("Benjamin Pavard", "Good Defender", "FB", 83),
        ("Denzel Dumfries", "Average", "FB", 80),
        ("Federico Dimarco", "Good Defender", "FB", 82),
        ("Nicolo Barella", "Good Midfielder", "CM", 85),
        ("Marcelo Brozovic", "Good Midfielder", "DM", 84),
        ("Hakan Calhanoglu", "Good Midfielder", "CM", 84),
        ("Henrikh Mkhitaryan", "Good Midfielder", "AM", 82),
        ("Lautaro Martinez", "Good Striker", "ST", 88),
        ("Marcus Thuram", "Good Striker", "ST", 83),
        ("Piotr Zielinski", "Good Midfielder", "CM", 82)
    ],
    "AC Milan": [
        ("Mike Maignan", "Good Goalkeeper", "GK", 86),
        ("Marco Sportiello", "Average", "GK", 78),
        ("Fikayo Tomori", "Good Defender", "CB", 83),
        ("Simon Kjaer", "Good Defender", "CB", 82),
        ("Theo Hernandez", "Good Defender", "FB", 85),
        ("Davide Calabria", "Average", "FB", 80),
        ("Pierre Kalulu", "Average", "FB", 79),
        ("Ismael Bennacer", "Good Midfielder", "DM", 83),
        ("Sandro Tonali", "Good Midfielder", "CM", 83),
        ("Ruben Loftus-Cheek", "Average", "CM", 79),
        ("Tijjani Reijnders", "Good Midfielder", "CM", 82),
        ("Christian Pulisic", "Good Midfielder", "W", 82),
        ("Rafael Leao", "Good Midfielder", "W", 86),
        ("Olivier Giroud", "Good Striker", "ST", 83),
        ("Luka Jovic", "Average", "ST", 79)
    ],
    "Juventus": [
        ("Wojciech Szczesny", "Good Goalkeeper", "GK", 85),
        ("Mattia Perin", "Average", "GK", 79),
        ("Gleison Bremer", "Good Defender", "CB", 84),
        ("Danilo", "Average", "CB", 81),
        ("Federico Gatti", "Average", "CB", 79),
        ("Alex Sandro", "Average", "FB", 79),
        ("Andrea Cambiaso", "Average", "FB", 78),
        ("Manuel Locatelli", "Average", "CM", 80),
        ("Adrien Rabiot", "Good Midfielder", "CM", 82),
        ("Weston McKennie", "Average", "CM", 79),
        ("Paul Pogba", "Good Midfielder", "CM", 81),
        ("Federico Chiesa", "Good Midfielder", "W", 83),
        ("Angel Di Maria", "Good Midfielder", "W", 82),
        ("Kenan Yildiz", "Promising", "W", 76),
        ("Dusan Vlahovic", "Good Striker", "ST", 84),
        ("Arkadiusz Milik", "Average", "ST", 79)
    ],
    "Napoli": [
        ("Alex Meret", "Average", "GK", 80),
        ("Pierluigi Gollini", "Average", "GK", 77),
        ("Amir Rrahmani", "Average", "CB", 80),
        ("Kim Min-jae", "Good Defender", "CB", 84),
        ("Juan Jesus", "Average", "CB", 78),
        ("Mathias Olivera", "Average", "FB", 78),
        ("Giovanni Di Lorenzo", "Average", "FB", 79),
        ("Andre-Frank Zambo Anguissa", "Good Midfielder", "CM", 82),
        ("Stanislav Lobotka", "Good Midfielder", "DM", 82),
        ("Piotr Zielinski", "Good Midfielder", "CM", 82),
        ("Khvicha Kvaratskhelia", "Good Midfielder", "W", 84),
        ("Matteo Politano", "Average", "W", 80),
        ("Hirving Lozano", "Average", "W", 80),
        ("Victor Osimhen", "Good Striker", "ST", 86),
        ("Giovanni Simeone", "Average", "ST", 78)
    ],
    "Roma": [
        ("Rui Patricio", "Good Goalkeeper", "GK", 83),
        ("Mile Svilar", "Promising", "GK", 77),
        ("Chris Smalling", "Good Defender", "CB", 82),
        ("Gianluca Mancini", "Average", "CB", 80),
        ("Roger Ibanez", "Average", "CB", 80),
        ("Leonardo Spinazzola", "Average", "FB", 79),
        ("Rick Karsdorp", "Average", "FB", 78),
        ("Bryan Cristante", "Average", "CM", 79),
        ("Lorenzo Pellegrini", "Good Midfielder", "AM", 82),
        ("Nemanja Matic", "Average", "DM", 78),
        ("Paulo Dybala", "Good Midfielder", "AM", 85),
        ("Stephan El Shaarawy", "Average", "W", 78),
        ("Tammy Abraham", "Average", "ST", 79),
        ("Romelu Lukaku", "Good Striker", "ST", 82)
    ],
    "Lazio": [
        ("Ivan Provedel", "Average", "GK", 80),
        ("Luis Maximiano", "Average", "GK", 77),
        ("Alessio Romagnoli", "Average", "CB", 80),
        ("Mario Gila", "Average", "CB", 78),
        ("Patric", "Average", "CB", 78),
        ("Adam Marusic", "Average", "FB", 78),
        ("Manuel Lazzari", "Average", "FB", 78),
        ("Sergej Milinkovic-Savic", "Good Midfielder", "CM", 84),
        ("Danilo Cataldi", "Average", "CM", 79),
        ("Luis Alberto", "Good Midfielder", "AM", 82),
        ("Felipe Anderson", "Average", "W", 79),
        ("Pedro", "Average", "W", 78),
        ("Ciro Immobile", "Good Striker", "ST", 82),
        ("Taty Castellanos", "Average", "ST", 78)
    ],
    "Atalanta": [
        ("Juan Musso", "Average", "GK", 80),
        ("Marco Carnesecchi", "Promising", "GK", 78),
        ("Jose Luis Palomino", "Average", "CB", 79),
        ("Berat Djimsiti", "Average", "CB", 79),
        ("Sead Kolasinac", "Average", "CB", 78),
        ("Davide Zappacosta", "Average", "FB", 78),
        ("Matteo Ruggeri", "Average", "FB", 77),
        ("Marten de Roon", "Average", "CM", 79),
        ("Ederson", "Good Midfielder", "CM", 82),
        ("Mario Pasalic", "Average", "CM", 79),
        ("Ademola Lookman", "Good Midfielder", "W", 82),
        ("Gianluca Scamacca", "Average", "ST", 79),
        ("Aleksei Miranchuk", "Average", "AM", 78)
    ],
    "Fiorentina": [
        ("Pietro Terracciano", "Average", "GK", 79),
        ("Oliver Christensen", "Average", "GK", 76),
        ("Nikola Milenkovic", "Good Defender", "CB", 83),
        ("Lucas Martinez Quarta", "Average", "CB", 79),
        ("Dodo", "Average", "FB", 78),
        ("Cristiano Biraghi", "Average", "FB", 78),
        ("Giacomo Bonaventura", "Average", "CM", 78),
        ("Sofyan Amrabat", "Good Midfielder", "DM", 82),
        ("Nico Gonzalez", "Average", "W", 80),
        ("Andrea Belotti", "Good Striker", "ST", 80),
        ("Lucas Beltran", "Average", "ST", 78),
        ("Riccardo Sottil", "Average", "W", 77)
    ],
    "Bologna": [
        ("Lukasz Skorupski", "Average", "GK", 79),
        ("Federico Ravaglia", "Average", "GK", 75),
        ("Riccardo Calafiori", "Average", "CB", 79),
        ("John Lucumi", "Average", "CB", 78),
        ("Sam Beukema", "Average", "CB", 78),
        ("Lorenzo De Silvestri", "Average", "FB", 77),
        ("Stefan Posch", "Average", "FB", 78),
        ("Remo Freuler", "Average", "CM", 79),
        ("Lewis Ferguson", "Good Midfielder", "CM", 81),
        ("Jesper Karlsson", "Average", "W", 77),
        ("Riccardo Orsolini", "Average", "W", 79),
        ("Joshua Zirkzee", "Good Striker", "ST", 80),
        ("Santiago Castro", "Average", "ST", 77)
    ],
    "Torino": [
        ("Vanja Milinkovic-Savic", "Good Goalkeeper", "GK", 82),
        ("Luca Gemello", "Average", "GK", 75),
        ("Alessandro Buongiorno", "Good Defender", "CB", 81),
        ("Ricardo Rodriguez", "Average", "CB", 78),
        ("Perr Schuurs", "Average", "CB", 78),
        ("Mergim Vojvoda", "Average", "FB", 77),
        ("Valentino Lazaro", "Average", "FB", 77),
        ("Sasa Lukic", "Average", "CM", 78),
        ("Ivan Ilic", "Average", "CM", 77),
        ("Antonio Sanabria", "Average", "ST", 78),
        ("Duvan Zapata", "Average", "ST", 78)
    ],
    "Monza": [
        ("Michele Di Gregorio", "Good Goalkeeper", "GK", 81),
        ("Alessio Cragno", "Average", "GK", 76),
        ("Pablo Mari", "Average", "CB", 78),
        ("Luca Caldirola", "Average", "CB", 77),
        ("Darmian", "Average", "FB", 78),
        ("Carlos Augusto", "Average", "FB", 78),
        ("Matteo Pessina", "Average", "CM", 79),
        ("Roberto Gagliardini", "Average", "CM", 77),
        ("Gianluca Caprari", "Average", "W", 77),
        ("Dany Mota", "Average", "ST", 78)
    ],

    # -----------------------------------------------------------------
    # Ligue 1 (France)
    # -----------------------------------------------------------------
    "Paris Saint-Germain": [
        ("Gianluigi Donnarumma", "Good Goalkeeper", "GK", 88),
        ("Keylor Navas", "Good Goalkeeper", "GK", 85),
        ("Marquinhos", "Good Defender", "CB", 87),
        ("Lucas Hernandez", "Good Defender", "CB", 84),
        ("Milan Skriniar", "Good Defender", "CB", 85),
        ("Achraf Hakimi", "Good Defender", "FB", 84),
        ("Nuno Mendes", "Good Defender", "FB", 84),
        ("Vitinha", "Good Midfielder", "CM", 84),
        ("Warren Zaire-Emery", "Promising", "CM", 81),
        ("Marco Asensio", "Good Midfielder", "W", 82),
        ("Ousmane Dembele", "Good Midfielder", "W", 84),
        ("Bradley Barcola", "Average", "W", 79),
        ("Randal Kolo Muani", "Good Striker", "ST", 81),
        ("Goncalo Ramos", "Good Striker", "ST", 82),
        ("Kylian Mbappe", "Good Striker", "ST", 92)
    ],
    "Monaco": [
        ("Philipp Kohn", "Average", "GK", 79),
        ("Radoslaw Majecki", "Average", "GK", 76),
        ("Guillermo Maripan", "Average", "CB", 80),
        ("Benoit Badiashile", "Average", "CB", 79),
        ("Axel Disasi", "Good Defender", "CB", 81),
        ("Vanderson", "Average", "FB", 78),
        ("Caio Henrique", "Average", "FB", 79),
        ("Youssouf Fofana", "Good Midfielder", "CM", 82),
        ("Mohamed Camara", "Good Midfielder", "DM", 80),
        ("Aleksandr Golovin", "Average", "AM", 79),
        ("Takumi Minamino", "Average", "W", 78),
        ("Wissam Ben Yedder", "Good Striker", "ST", 81),
        ("Folarin Balogun", "Promising", "ST", 79)
    ],
    "Marseille": [
        ("Pau Lopez", "Good Goalkeeper", "GK", 82),
        ("Ruben Blanco", "Average", "GK", 77),
        ("Chancel Mbemba", "Average", "CB", 79),
        ("Leonardo Balerdi", "Average", "CB", 78),
        ("Samuel Gigot", "Average", "CB", 78),
        ("Jonathan Clauss", "Average", "FB", 78),
        ("Jordan Amavi", "Average", "FB", 77),
        ("Jordan Veretout", "Average", "CM", 79),
        ("Geoffrey Kondogbia", "Average", "CM", 78),
        ("Azzedine Ounahi", "Average", "CM", 78),
        ("Dimitri Payet", "Good Midfielder", "AM", 81),
        ("Pierre-Emerick Aubameyang", "Good Striker", "ST", 81),
        ("Alexis Sanchez", "Average", "ST", 79),
        ("Iliman Ndiaye", "Average", "W", 78)
    ],
    "Lyon": [
        ("Anthony Lopes", "Average", "GK", 79),
        ("Remy Descamps", "Average", "GK", 75),
        ("Jake O'Brien", "Average", "CB", 78),
        ("Duje Caleta-Car", "Average", "CB", 78),
        ("Mamadou Sarr", "Promising", "CB", 76),
        ("Nicolas Tagliafico", "Average", "FB", 78),
        ("Sael Kumbedi", "Average", "FB", 76),
        ("Corentin Tolisso", "Average", "CM", 78),
        ("Maxence Caqueret", "Good Midfielder", "CM", 80),
        ("Rayan Cherki", "Good Midfielder", "AM", 81),
        ("Alexandre Lacazette", "Good Striker", "ST", 81),
        ("Gift Orban", "Average", "ST", 78),
        ("Ernest Nuamah", "Average", "W", 77)
    ],
    "Lille": [
        ("Lucas Chevalier", "Good Goalkeeper", "GK", 82),
        ("Vito Mannone", "Average", "GK", 76),
        ("Jose Fonte", "Average", "CB", 78),
        ("Alexsandro", "Average", "CB", 79),
        ("Leny Yoro", "Good Defender", "CB", 81),
        ("Bafode Diakite", "Average", "FB", 78),
        ("Ismaily", "Average", "FB", 77),
        ("Benjamin Andre", "Average", "CM", 79),
        ("Angel Gomes", "Average", "AM", 77),
        ("Edon Zhegrova", "Average", "W", 79),
        ("Jonathan David", "Good Striker", "ST", 83),
        ("Hatem Ben Arfa", "Average", "W", 75)
    ],
    "Rennes": [
        ("Steve Mandanda", "Average", "GK", 79),
        ("Gauthier Gallon", "Average", "GK", 75),
        ("Arthur Theate", "Average", "CB", 79),
        ("Joe Rodon", "Average", "CB", 78),
        ("Christopher Wooh", "Average", "CB", 77),
        ("Adrien Truffert", "Average", "FB", 78),
        ("Lorenz Assignon", "Average", "FB", 76),
        ("Bourigeaud", "Good Midfielder", "CM", 81),
        ("Enzo Le Fee", "Average", "AM", 78),
        ("Martin Terrier", "Average", "W", 80),
        ("Jeremy Doku", "Average", "W", 78),
        ("Arnaud Kalimuendo", "Average", "ST", 78)
    ],
    "Nice": [
        ("Marcin Bulka", "Average", "GK", 79),
        ("Kasper Schmeichel", "Good Goalkeeper", "GK", 81),
        ("Dante", "Average", "CB", 79),
        ("Jean-Clair Todibo", "Good Defender", "CB", 81),
        ("Mattia Viti", "Average", "CB", 77),
        ("Jordan Lotomba", "Average", "FB", 77),
        ("Melvin Bard", "Average", "FB", 77),
        ("Khephren Thuram", "Good Midfielder", "CM", 81),
        ("Pablo Rosario", "Average", "CM", 78),
        ("Hicham Boudaoui", "Average", "AM", 77),
        ("Terem Moffi", "Average", "ST", 78),
        ("Gaetan Laborde", "Average", "ST", 78)
    ],
    "Lens": [
        ("Brice Samba", "Average", "GK", 79),
        ("Jean-Louis Leca", "Average", "GK", 76),
        ("Kevin Danso", "Average", "CB", 80),
        ("Facundo Medina", "Average", "CB", 79),
        ("Jonathan Gradit", "Average", "CB", 78),
        ("Przemyslaw Frankowski", "Average", "FB", 78),
        ("Deiver Machado", "Average", "FB", 77),
        ("Salis Abdul Samed", "Average", "DM", 79),
        ("Seko Fofana", "Good Midfielder", "CM", 82),
        ("Florian Sotoca", "Average", "ST", 78),
        ("Lois Openda", "Good Striker", "ST", 82)
    ],
    "Montpellier": [
        ("Benjamin Lecomte", "Average", "GK", 78),
        ("Dimitry Bertaud", "Average", "GK", 75),
        ("Mamadou Sakho", "Average", "CB", 78),
        ("Christopher Jullien", "Average", "CB", 78),
        ("Becir Omeragic", "Average", "CB", 76),
        ("Issiaga Sylla", "Average", "FB", 77),
        ("Arnaud Souquet", "Average", "FB", 77),
        ("Jordan Ferri", "Average", "CM", 78),
        ("Téji Savanier", "Good Midfielder", "AM", 81),
        ("Wahbi Khazri", "Average", "AM", 78),
        ("Akor Adams", "Average", "ST", 77)
    ],
    "Strasbourg": [
        ("Matz Sels", "Average", "GK", 79),
        ("Alaa Bellaarouch", "Average", "GK", 75),
        ("Gerzino Nyamsi", "Average", "CB", 77),
        ("Lucas Perrin", "Average", "CB", 77),
        ("Marquinhos", "Average", "FB", 78),
        ("Frederic Guilbert", "Average", "FB", 77),
        ("Ibrahima Sissoko", "Average", "CM", 78),
        ("Sanjin Prcic", "Average", "CM", 77),
        ("Habib Diallo", "Average", "ST", 78),
        ("Emanuel Emegha", "Promising", "ST", 76)
    ],
    "Toulouse": [
        ("Guillaume Restes", "Average", "GK", 78),
        ("Kjetil Haug", "Average", "GK", 75),
        ("Logan Costa", "Average", "CB", 77),
        ("Rasmus Nicolaisen", "Average", "CB", 78),
        ("Mikkel Desler", "Average", "FB", 76),
        ("Gabriel Suazo", "Average", "FB", 76),
        ("Stijn Spierings", "Average", "CM", 78),
        ("Vincent Sierro", "Average", "CM", 77),
        ("Thijs Dallinga", "Good Striker", "ST", 80),
        ("Zakaria Aboukhlal", "Average", "W", 77)
    ],
    "Brest": [
        ("Marco Bizot", "Average", "GK", 78),
        ("Gregoire Coudert", "Average", "GK", 74),
        ("Brendan Chardonnet", "Average", "CB", 78),
        ("Lilian Brassier", "Average", "CB", 78),
        ("Jordan Amavi", "Average", "FB", 77),
        ("Romain Del Castillo", "Average", "W", 77),
        ("Pierre Lees-Melou", "Average", "CM", 78),
        ("Hugo Magnetti", "Average", "CM", 77),
        ("Steve Mounie", "Average", "ST", 77)
    ],
    "Reims": [
        ("Yehvann Diouf", "Average", "GK", 78),
        ("Predrag Rajkovic", "Average", "GK", 77),
        ("Yunis Abdelhamid", "Average", "CB", 78),
        ("Joseph Okumu", "Average", "CB", 77),
        ("Thomas Foket", "Average", "FB", 77),
        ("Maxime Busi", "Average", "FB", 76),
        ("Marshall Munetsi", "Average", "CM", 78),
        ("Alexis Flips", "Average", "AM", 77),
        ("Junya Ito", "Average", "W", 78),
        ("Folarin Balogun", "Promising", "ST", 79)
    ],
    "Metz": [
        ("Alexandre Oukidja", "Average", "GK", 77),
        ("Marc-Aurele Caillard", "Average", "GK", 74),
        ("Fali Cande", "Average", "CB", 76),
        ("Ismaël Traoré", "Average", "CB", 76),
        ("Matthieu Udol", "Average", "FB", 76),
        ("Lamine Camara", "Average", "CM", 77),
        ("Habib Maiga", "Average", "CM", 76),
        ("Georges Mikautadze", "Average", "ST", 78)
    ],
    "Lorient": [
        ("Yvon Mvogo", "Average", "GK", 77),
        ("Benjamin Leroy", "Average", "GK", 74),
        ("Montassar Talbi", "Average", "CB", 77),
        ("Julien Laporte", "Average", "CB", 76),
        ("Vincent Le Goff", "Average", "FB", 76),
        ("Laurent Abergel", "Average", "CM", 77),
        ("Enzo Le Fee", "Average", "AM", 78),
        ("Bamba Dieng", "Average", "ST", 77)
    ],
    "Clermont Foot": [
        ("Mory Diaw", "Average", "GK", 76),
        ("Maxime Dupé", "Average", "GK", 75),
        ("Cedric Hountondji", "Average", "CB", 76),
        ("Mateusz Wieteska", "Average", "CB", 75),
        ("Neto Borges", "Average", "FB", 75),
        ("Johan Gastien", "Average", "CM", 76),
        ("Muhammed Cham", "Average", "W", 75),
        ("Komnen Andric", "Average", "ST", 75)
    ],
    "Le Havre": [
        ("Arthur Desmas", "Average", "GK", 76),
        ("Mohamed Diaw", "Average", "GK", 73),
        ("Arouna Sangante", "Average", "CB", 76),
        ("Gautier Lloris", "Average", "CB", 75),
        ("Loic Nego", "Average", "FB", 75),
        ("Abdoulaye Toure", "Average", "CM", 76),
        ("Josue Casimir", "Average", "W", 75),
        ("Mohamed Bayo", "Average", "ST", 77)
    ],
    "Nantes": [
        ("Alban Lafont", "Good Goalkeeper", "GK", 80),
        ("Remy Descamps", "Average", "GK", 75),
        ("Jean-Charles Castelletto", "Average", "CB", 78),
        ("Nicolas Pallois", "Average", "CB", 78),
        ("Nicolas Cozza", "Average", "FB", 76),
        ("Marcus Coco", "Average", "W", 76),
        ("Pedro Chirivella", "Average", "CM", 77),
        ("Florent Mollet", "Average", "AM", 77),
        ("Mostafa Mohamed", "Average", "ST", 77)
    ],

    # -----------------------------------------------------------------
    # Major European clubs
    # -----------------------------------------------------------------
    "Ajax": [
        ("Gerónimo Rulli", "Good Goalkeeper", "GK", 81),
        ("Remko Pasveer", "Average", "GK", 78),
        ("Jurrien Timber", "Good Defender", "CB", 82),
        ("Calvin Bassey", "Average", "CB", 79),
        ("Josip Sutalo", "Average", "CB", 78),
        ("Devyne Rensch", "Average", "FB", 77),
        ("Owen Wijndal", "Average", "FB", 77),
        ("Edson Alvarez", "Good Midfielder", "DM", 82),
        ("Kenneth Taylor", "Average", "CM", 78),
        ("Steven Berghuis", "Good Midfielder", "AM", 81),
        ("Mohammed Kudus", "Good Midfielder", "AM", 81),
        ("Steven Bergwijn", "Average", "W", 80),
        ("Brian Brobbey", "Average", "ST", 78)
    ],
    "PSV Eindhoven": [
        ("Walter Benítez", "Good Goalkeeper", "GK", 82),
        ("Boy Waterman", "Average", "GK", 76),
        ("André Ramalho", "Average", "CB", 79),
        ("Jordan Teze", "Average", "FB", 78),
        ("Patrick van Aanholt", "Average", "FB", 77),
        ("Marco van Ginkel", "Average", "CM", 78),
        ("Ibrahim Sangaré", "Good Midfielder", "DM", 81),
        ("Joey Veerman", "Good Midfielder", "CM", 81),
        ("Xavi Simons", "Good Midfielder", "AM", 83),
        ("Johan Bakayoko", "Average", "W", 78),
        ("Luuk de Jong", "Good Striker", "ST", 81),
        ("Noa Lang", "Good Midfielder", "W", 81)
    ],
    "Feyenoord": [
        ("Justin Bijlow", "Average", "GK", 80),
        ("Timon Wellenreuther", "Average", "GK", 77),
        ("David Hancko", "Average", "CB", 79),
        ("Lutsharel Geertruida", "Average", "CB", 80),
        ("Gernot Trauner", "Average", "CB", 78),
        ("Quilindschy Hartman", "Average", "FB", 77),
        ("Marcos Lopez", "Average", "FB", 76),
        ("Stéphano Carrillo", "Average", "CM", 77),
        ("Mats Wieffer", "Average", "DM", 79),
        ("Quinten Timber", "Average", "CM", 78),
        ("Calvin Stengs", "Average", "W", 78),
        ("Alireza Jahanbakhsh", "Average", "W", 78),
        ("Santiago Gimenez", "Good Striker", "ST", 82)
    ],
    "Benfica": [
        ("Anatoliy Trubin", "Good Goalkeeper", "GK", 81),
        ("Vlachodimos", "Good Goalkeeper", "GK", 82),
        ("Nicolás Otamendi", "Good Defender", "CB", 84),
        ("Antonio Silva", "Good Defender", "CB", 82),
        ("Morato", "Average", "CB", 79),
        ("Alexander Bah", "Average", "FB", 79),
        ("Álex Grimaldo", "Good Defender", "FB", 83),
        ("Florentino Luís", "Average", "DM", 79),
        ("João Neves", "Promising", "CM", 79),
        ("Rafa Silva", "Good Midfielder", "W", 81),
        ("Ángel Di María", "Good Midfielder", "W", 82),
        ("David Neres", "Good Midfielder", "W", 80),
        ("Gonçalo Ramos", "Good Striker", "ST", 82),
        ("Petar Musa", "Average", "ST", 77)
    ],
    "Porto": [
        ("Diogo Costa", "Good Goalkeeper", "GK", 84),
        ("Cláudio Ramos", "Average", "GK", 78),
        ("Pepe", "Average", "CB", 80),
        ("David Carmo", "Average", "CB", 78),
        ("Zaidu", "Average", "FB", 77),
        ("Wendell", "Average", "FB", 77),
        ("Otávio", "Good Midfielder", "CM", 80),
        ("Marko Grujić", "Average", "CM", 78),
        ("Alan Varela", "Average", "DM", 78),
        ("Bruno Costa", "Average", "CM", 77),
        ("Pepê", "Good Midfielder", "W", 80),
        ("Galeno", "Good Midfielder", "W", 81),
        ("Evanilson", "Good Striker", "ST", 80),
        ("Mehdi Taremi", "Good Striker", "ST", 82)
    ],
    "Sporting CP": [
        ("Antonio Adán", "Good Goalkeeper", "GK", 81),
        ("Franco Israel", "Average", "GK", 77),
        ("Sebastián Coates", "Good Defender", "CB", 83),
        ("Ousmane Diomande", "Good Defender", "CB", 82),
        ("Gonçalo Inácio", "Good Defender", "CB", 81),
        ("Ricardo Esgaio", "Average", "FB", 78),
        ("Nuno Santos", "Average", "FB", 78),
        ("Morten Hjulmand", "Good Midfielder", "DM", 81),
        ("Manuel Ugarte", "Good Midfielder", "DM", 82),
        ("Pedro Gonçalves", "Good Midfielder", "AM", 82),
        ("Marcus Edwards", "Good Midfielder", "W", 80),
        ("Trincão", "Good Midfielder", "W", 80),
        ("Viktor Gyökeres", "Good Striker", "ST", 84),
        ("Paulinho", "Average", "ST", 77)
    ],
    "Celtic": [
        ("Joe Hart", "Average", "GK", 78),
        ("Scott Bain", "Average", "GK", 75),
        ("Cameron Carter-Vickers", "Average", "CB", 79),
        ("Alistair Johnston", "Average", "FB", 78),
        ("Greg Taylor", "Average", "FB", 77),
        ("Anthony Ralston", "Average", "FB", 76),
        ("Callum McGregor", "Good Midfielder", "CM", 81),
        ("Reo Hatate", "Average", "CM", 78),
        ("Matt O'Riley", "Good Midfielder", "AM", 80),
        ("Daizen Maeda", "Average", "ST", 77),
        ("Kyogo Furuhashi", "Good Striker", "ST", 80),
        ("Liel Abada", "Average", "W", 78)
    ],
    "Rangers": [
        ("Jack Butland", "Average", "GK", 79),
        ("Robby McCrorie", "Average", "GK", 75),
        ("Connor Goldson", "Average", "CB", 79),
        ("John Souttar", "Average", "CB", 78),
        ("Borna Barisic", "Average", "FB", 78),
        ("James Tavernier", "Average", "FB", 79),
        ("Ryan Jack", "Average", "CM", 77),
        ("Todd Cantwell", "Average", "AM", 78),
        ("Tom Lawrence", "Average", "W", 78),
        ("Cyriel Dessers", "Average", "ST", 77),
        ("Abdallah Sima", "Average", "ST", 76)
    ],
    "Galatasaray": [
        ("Fernando Muslera", "Good Goalkeeper", "GK", 82),
        ("Günay Güvenç", "Average", "GK", 75),
        ("Victor Nelsson", "Good Defender", "CB", 82),
        ("Kaan Ayhan", "Average", "CB", 79),
        ("Abdülkerim Bardakcı", "Average", "CB", 78),
        ("Sacha Boey", "Average", "FB", 79),
        ("Kadeem Harris", "Average", "FB", 76),
        ("Lucas Torreira", "Good Midfielder", "DM", 81),
        ("Kerem Demirbay", "Good Midfielder", "CM", 80),
        ("Hakan Çalhanoğlu", "Good Midfielder", "AM", 85),
        ("Dries Mertens", "Average", "AM", 79),
        ("Wilfried Zaha", "Good Midfielder", "W", 82),
        ("Mauro Icardi", "Good Striker", "ST", 82)
    ],
    "Fenerbahce": [
        ("Dominik Livaković", "Good Goalkeeper", "GK", 83),
        ("İrfan Can Eğribayat", "Average", "GK", 76),
        ("Alexander Djiku", "Average", "CB", 80),
        ("Bright Osayi-Samuel", "Average", "FB", 78),
        ("Ferdi Kadioglu", "Good Defender", "FB", 80),
        ("İsmail Yüksek", "Average", "CM", 78),
        ("Fred", "Good Midfielder", "CM", 82),
        ("Sebastian Szymanski", "Good Midfielder", "AM", 80),
        ("Dusan Tadic", "Good Midfielder", "W", 82),
        ("Edin Dzeko", "Good Striker", "ST", 82),
        ("Youssef En-Nesyri", "Good Striker", "ST", 81)
    ],
    "Besiktas": [
        ("Mert Günok", "Average", "GK", 78),
        ("Ersin Destanoglu", "Average", "GK", 75),
        ("Welinton", "Average", "CB", 77),
        ("Necip Uysal", "Average", "CB", 76),
        ("Valentin Rosier", "Average", "FB", 78),
        ("Arthur Masuaku", "Average", "FB", 77),
        ("Salih Ucan", "Average", "CM", 76),
        ("Gedson Fernandes", "Average", "CM", 78),
        ("Rashica", "Average", "W", 78),
        ("Vincent Aboubakar", "Average", "ST", 78),
        ("Cenk Tosun", "Average", "ST", 77)
    ],
    "Club Brugge": [
        ("Simon Mignolet", "Good Goalkeeper", "GK", 82),
        ("Nordin Jackers", "Average", "GK", 76),
        ("Brandon Mechele", "Average", "CB", 79),
        ("Joel Ordóñez", "Average", "CB", 77),
        ("Noa Lang", "Good Midfielder", "W", 81),
        ("Tajon Buchanan", "Average", "W", 78),
        ("Hans Vanaken", "Good Midfielder", "AM", 82),
        ("Raphael Onyedika", "Average", "DM", 78),
        ("Ferran Jutglà", "Average", "ST", 77),
        ("Skov Olsen", "Average", "W", 78)
    ],

    # -----------------------------------------------------------------
    # MLS (USA)
    # -----------------------------------------------------------------
    "Inter Miami": [
        ("Drake Callender", "Average", "GK", 78),
        ("DeAndre Yedlin", "Average", "FB", 76),
        ("Jordi Alba", "Good Defender", "FB", 81),
        ("Sergio Busquets", "Good Midfielder", "DM", 83),
        ("Lionel Messi", "Good Midfielder", "W", 90),
        ("Luis Suarez", "Good Striker", "ST", 84),
        ("David Ruiz", "Average", "CM", 76),
        ("Diego Gomez", "Promising", "AM", 75),
        ("Federico Redondo", "Average", "CM", 77),
        ("Matias Rojas", "Average", "AM", 78),
        ("Julian Gressel", "Average", "W", 76)
    ],
    "LAFC": [
        ("Hugo Lloris", "Good Goalkeeper", "GK", 85),
        ("Maxime Crepeau", "Average", "GK", 78),
        ("Aaron Long", "Average", "CB", 78),
        ("Jesus Murillo", "Average", "CB", 78),
        ("Diego Palacios", "Average", "FB", 77),
        ("Ryan Hollingshead", "Average", "FB", 77),
        ("Eduard Atuesta", "Good Midfielder", "CM", 80),
        ("Kellyn Acosta", "Average", "CM", 78),
        ("Carlos Vela", "Good Midfielder", "W", 83),
        ("Denis Bouanga", "Good Midfielder", "W", 81),
        ("Olivier Giroud", "Good Striker", "ST", 83)
    ],
    "LA Galaxy": [
        ("Jonathan Bond", "Average", "GK", 77),
        ("Javain Brown", "Average", "FB", 76),
        ("Maya Yoshida", "Good Defender", "CB", 80),
        ("Jalen Neal", "Average", "CB", 76),
        ("Gastón Brugman", "Average", "CM", 77),
        ("Riqui Puig", "Good Midfielder", "AM", 81),
        ("Marco Reus", "Good Midfielder", "AM", 82),
        ("Joseph Paintsil", "Average", "W", 78),
        ("Dejan Joveljic", "Average", "ST", 78),
        ("Gabriel Pec", "Average", "W", 77)
    ],
    "Cincinnati": [
        ("Roman Celentano", "Average", "GK", 78),
        ("Matt Miazga", "Good Defender", "CB", 79),
        ("Yerson Mosquera", "Average", "CB", 78),
        ("Obinna Nwobodo", "Average", "CM", 77),
        ("Luciano Acosta", "Good Midfielder", "AM", 82),
        ("Brenner", "Good Striker", "ST", 79),
        ("Sergio Santos", "Average", "ST", 77)
    ],
    "Columbus Crew": [
        ("Patrick Schulte", "Average", "GK", 78),
        ("Steven Moreira", "Average", "FB", 77),
        ("Jonathan Mensah", "Average", "CB", 78),
        ("Darlington Nagbe", "Good Midfielder", "CM", 81),
        ("Lucas Zelarayan", "Good Midfielder", "AM", 80),
        ("Cucho Hernandez", "Good Striker", "ST", 81)
    ],
    "New York Red Bulls": [
        ("Carlos Coronel", "Average", "GK", 78),
        ("John Tolkin", "Average", "FB", 77),
        ("Andres Reyes", "Average", "CB", 77),
        ("Lewis Morgan", "Average", "W", 77),
        ("Emil Forsberg", "Good Midfielder", "AM", 82)
    ],
    "Atlanta United": [
        ("Brad Guzan", "Average", "GK", 78),
        ("Miles Robinson", "Good Defender", "CB", 80),
        ("Andrew Gutman", "Average", "FB", 76),
        ("Thiago Almada", "Good Midfielder", "AM", 81),
        ("Saba Lobjanidze", "Average", "W", 78),
        ("Giorgos Giakoumakis", "Good Striker", "ST", 79)
    ],
    "Seattle Sounders": [
        ("Stefan Frei", "Good Goalkeeper", "GK", 81),
        ("Yeimar Gomez", "Average", "CB", 77),
        ("João Paulo", "Good Midfielder", "CM", 80),
        ("Nouhou", "Average", "FB", 77),
        ("Jordan Morris", "Good Midfielder", "W", 80),
        ("Raul Ruidiaz", "Good Striker", "ST", 80)
    ],
    "Philadelphia Union": [
        ("Andre Blake", "Good Goalkeeper", "GK", 81),
        ("Kai Wagner", "Average", "FB", 78),
        ("Jakob Glesnes", "Average", "CB", 78),
        ("José Martínez", "Average", "CM", 78),
        ("Daniel Gazdag", "Good Midfielder", "AM", 80)
    ],
    "Toronto FC": [
        ("Sean Johnson", "Average", "GK", 78),
        ("Federico Bernardeschi", "Good Midfielder", "W", 80),
        ("Lorenzo Insigne", "Good Midfielder", "W", 82),
        ("Deandre Kerr", "Average", "ST", 76)
    ],
    "CF Montreal": [
        ("Jonathan Sirois", "Average", "GK", 76),
        ("Joel Waterman", "Average", "CB", 75),
        ("Victor Wanyama", "Average", "CM", 78),
        ("Mihailovic", "Average", "AM", 77),
        ("Mason Toye", "Average", "ST", 76)
    ],
    "Charlotte FC": [
        ("Kristijan Kahlina", "Average", "GK", 78),
        ("Adilson Malanda", "Average", "CB", 76),
        ("Ashley Westwood", "Average", "CM", 78),
        ("Karol Swiderski", "Average", "ST", 78)
    ],
    "DC United": [
        ("Tyler Miller", "Average", "GK", 77),
        ("Steven Birnbaum", "Average", "CB", 78),
        ("Christian Benteke", "Good Striker", "ST", 80)
    ],
    "Orlando City": [
        ("Pedro Gallese", "Average", "GK", 78),
        ("Robin Jansson", "Average", "CB", 77),
        ("Mauricio Pereyra", "Average", "AM", 77),
        ("Facundo Torres", "Good Midfielder", "W", 80)
    ],
    "New York City FC": [
        ("Matt Freese", "Average", "GK", 77),
        ("Thiago Martins", "Average", "CB", 77),
        ("Santiago Rodriguez", "Average", "AM", 78)
    ],
    "Houston Dynamo": [
        ("Steve Clark", "Average", "GK", 77),
        ("Erick Sviatchenko", "Average", "CB", 78),
        ("Hector Herrera", "Good Midfielder", "CM", 80),
        ("Sebastian Ferreira", "Average", "ST", 77)
    ],
    "FC Dallas": [
        ("Maarten Paes", "Average", "GK", 78),
        ("Jesús Ferreira", "Average", "ST", 77),
        ("Alan Velasco", "Average", "W", 77)
    ],
    "Sporting Kansas City": [
        ("Tim Melia", "Average", "GK", 78),
        ("Alan Pulido", "Average", "ST", 78)
    ],
    "Real Salt Lake": [
        ("Zac MacMath", "Average", "GK", 76),
        ("Justen Glad", "Average", "CB", 77),
        ("Chicho Arango", "Good Striker", "ST", 78)
    ],
    "Minnesota United": [
        ("Dayne St Clair", "Average", "GK", 77),
        ("Manny Dotson", "Average", "FB", 75),
        ("Bongokuhle Hlongwane", "Average", "W", 77)
    ],
    "Vancouver Whitecaps": [
        ("Yohei Takaoka", "Average", "GK", 76),
        ("Ranko Veselinovic", "Average", "CB", 76),
        ("Ryan Gauld", "Good Midfielder", "AM", 79),
        ("Brian White", "Average", "ST", 77)
    ],
    "Portland Timbers": [
        ("Stefan Cleveland", "Average", "GK", 76),
        ("Dario Zuparic", "Average", "CB", 76),
        ("Evander", "Good Midfielder", "AM", 79),
        ("Felipe Mora", "Average", "ST", 77)
    ],
    "San Jose Earthquakes": [
        ("Daniel De Sousa Britto", "Average", "GK", 76),
        ("Jonathan Mensah", "Average", "CB", 78),
        ("Cristian Espinoza", "Good Midfielder", "W", 80)
    ],
    "Austin FC": [
        ("Brad Stuver", "Average", "GK", 78),
        ("Cecilio Dominguez", "Average", "W", 77),
        ("Sebastien Driussi", "Good Midfielder", "AM", 79)
    ],
    "St. Louis City": [
        ("Roman Bürki", "Good Goalkeeper", "GK", 81),
        ("Tim Parker", "Average", "CB", 77),
        ("Eduard Löwen", "Average", "CM", 78),
        ("João Klauss", "Average", "ST", 77)
    ],
    "Nashville SC": [
        ("Joe Willis", "Average", "GK", 77),
        ("Walker Zimmerman", "Good Defender", "CB", 80),
        ("Hany Mukhtar", "Good Midfielder", "AM", 81)
    ],

    # -----------------------------------------------------------------
    # Brazilian Serie A
    # -----------------------------------------------------------------
    "Flamengo": [
        ("Rossi", "Good Goalkeeper", "GK", 81),
        ("Matheus Cunha", "Average", "GK", 75),
        ("Léo Pereira", "Average", "CB", 79),
        ("Fabrício Bruno", "Average", "CB", 78),
        ("David Luiz", "Good Defender", "CB", 81),
        ("Varela", "Average", "FB", 78),
        ("Ayrton Lucas", "Average", "FB", 78),
        ("Gerson", "Good Midfielder", "CM", 81),
        ("Erick Pulgar", "Good Midfielder", "DM", 80),
        ("De Arrascaeta", "Good Midfielder", "AM", 83),
        ("Bruno Henrique", "Good Midfielder", "W", 81),
        ("Gabigol", "Good Striker", "ST", 83),
        ("Pedro", "Good Striker", "ST", 82)
    ],
    "Palmeiras": [
        ("Weverton", "Good Goalkeeper", "GK", 81),
        ("Marcelo Lomba", "Average", "GK", 75),
        ("Gustavo Gómez", "Good Defender", "CB", 82),
        ("Murilo", "Average", "CB", 78),
        ("Piquerez", "Average", "FB", 79),
        ("Marcos Rocha", "Average", "FB", 77),
        ("Zé Rafael", "Average", "CM", 79),
        ("Raphael Veiga", "Good Midfielder", "AM", 81),
        ("Dudu", "Good Midfielder", "W", 81),
        ("Rony", "Average", "W", 78),
        ("Endrick", "Promising", "ST", 79)
    ],
    "Atletico Mineiro": [
        ("Everson", "Good Goalkeeper", "GK", 80),
        ("Matías Viña", "Average", "FB", 77),
        ("Maurício Lemos", "Average", "CB", 78),
        ("Battaglia", "Average", "CM", 78),
        ("Igor Gomes", "Average", "CM", 77),
        ("Gustavo Scarpa", "Good Midfielder", "AM", 80),
        ("Paulinho", "Good Midfielder", "W", 81),
        ("Hulk", "Good Midfielder", "W", 82),
        ("Deyverson", "Average", "ST", 78),
        ("Cadu", "Average", "ST", 76)
    ],
    "Fluminense": [
        ("Fábio", "Average", "GK", 79),
        ("Vitor Eudes", "Average", "GK", 74),
        ("Marlon", "Average", "CB", 78),
        ("Nino", "Good Defender", "CB", 80),
        ("Diogo Barbosa", "Average", "FB", 77),
        ("André", "Good Midfielder", "DM", 80),
        ("Martinelli", "Average", "CM", 77),
        ("Ganso", "Average", "AM", 78),
        ("Jhon Arias", "Good Midfielder", "W", 80),
        ("Keno", "Average", "W", 78),
        ("Germán Cano", "Good Striker", "ST", 80)
    ],
    "Sao Paulo": [
        ("Rafael", "Average", "GK", 78),
        ("Thiago Couto", "Average", "GK", 75),
        ("Diego Costa", "Average", "CB", 78),
        ("Robert Arboleda", "Good Defender", "CB", 79),
        ("Welington", "Average", "FB", 77),
        ("Igor Vinícius", "Average", "FB", 76),
        ("Pablo Maia", "Good Midfielder", "DM", 80),
        ("Alisson", "Average", "CM", 77),
        ("Lucas Moura", "Good Midfielder", "W", 82),
        ("Erick", "Average", "W", 76),
        ("Calleri", "Good Striker", "ST", 79)
    ],
    "Corinthians": [
        ("Cássio", "Good Goalkeeper", "GK", 80),
        ("Carlos Miguel", "Average", "GK", 75),
        ("Félix Torres", "Average", "CB", 78),
        ("Gustavo Henrique", "Average", "CB", 77),
        ("Hugo", "Average", "FB", 76),
        ("Fagner", "Average", "FB", 77),
        ("Raniele", "Average", "CM", 77),
        ("Igor Coronado", "Average", "AM", 77),
        ("Romero", "Average", "W", 77),
        ("Yuri Alberto", "Good Striker", "ST", 79)
    ],
    "Botafogo": [
        ("John", "Average", "GK", 78),
        ("Lucas Perri", "Good Goalkeeper", "GK", 80),
        ("Bastos", "Average", "CB", 78),
        ("Marçal", "Average", "CB", 77),
        ("Damián Suárez", "Average", "FB", 77),
        ("Marlon Freitas", "Average", "CM", 78),
        ("Gregore", "Average", "DM", 77),
        ("Eduardo", "Average", "AM", 78),
        ("Júnior Santos", "Good Midfielder", "W", 80),
        ("Luiz Henrique", "Good Midfielder", "W", 80),
        ("Tiquinho Soares", "Good Striker", "ST", 79)
    ],
    "Internacional": [
        ("Rochet", "Average", "GK", 78),
        ("Anthoni", "Average", "GK", 75),
        ("Vitão", "Average", "CB", 78),
        ("Mercado", "Average", "CB", 77),
        ("Renê", "Average", "FB", 76),
        ("Bustos", "Average", "FB", 76),
        ("Fernando", "Good Midfielder", "CM", 81),
        ("Alan Patrick", "Good Midfielder", "AM", 80),
        ("Wanderson", "Average", "W", 78),
        ("Borré", "Good Striker", "ST", 79),
        ("Enner Valencia", "Good Striker", "ST", 80)
    ],
    "Atletico Paranaense": [
        ("Bento", "Good Goalkeeper", "GK", 82),
        ("Mycael", "Average", "GK", 75),
        ("Kaique Rocha", "Average", "CB", 76),
        ("Thiago Heleno", "Average", "CB", 77),
        ("Esquivel", "Average", "FB", 76),
        ("Fernando", "Average", "DM", 78),
        ("Christian", "Average", "CM", 77),
        ("Pablo", "Average", "ST", 78),
        ("Mastriani", "Average", "ST", 77)
    ],
    "Gremio": [
        ("Marchesín", "Good Goalkeeper", "GK", 80),
        ("Adriel", "Average", "GK", 75),
        ("Rodrigo Caio", "Average", "CB", 77),
        ("Gustavo Martins", "Average", "CB", 76),
        ("Mayk", "Average", "FB", 76),
        ("Fábio", "Average", "CM", 77),
        ("Pepê", "Average", "CM", 77),
        ("Cristaldo", "Average", "AM", 77),
        ("Soteldo", "Average", "W", 77),
        ("Diego Costa", "Good Striker", "ST", 79)
    ],
    "Bahia": [
        ("Marcos Felipe", "Average", "GK", 77),
        ("Adriel", "Average", "GK", 75),
        ("Gabriel Xavier", "Average", "CB", 77),
        ("Kanu", "Average", "CB", 76),
        ("Luciano Juba", "Average", "FB", 76),
        ("Caio Alexandre", "Average", "CM", 78),
        ("Rezende", "Average", "DM", 77),
        ("Cauly", "Average", "AM", 77),
        ("Everaldo", "Average", "ST", 77),
        ("Ademir", "Average", "W", 77)
    ],
    "Cruzeiro": [
        ("Cássio", "Good Goalkeeper", "GK", 80),
        ("Lucas Silva", "Average", "CB", 77),
        ("Marlon", "Average", "CB", 77),
        ("Mastriani", "Average", "ST", 77),
        ("Matheus Pereira", "Good Midfielder", "AM", 81)
    ],
    "Fortaleza": [
        ("João Ricardo", "Average", "GK", 78),
        ("Marlon", "Average", "CB", 77),
        ("Tinga", "Average", "CB", 76),
        ("Pochettino", "Average", "W", 77),
        ("Lucero", "Good Striker", "ST", 78),
        ("Pikachu", "Average", "FB", 77)
    ],
    "Vasco da Gama": [
        ("Léo Jardim", "Average", "GK", 77),
        ("Léandro Brey", "Average", "GK", 75),
        ("Léandro Castro", "Average", "CB", 76),
        ("João Victor", "Average", "CB", 76),
        ("Lucas Piton", "Average", "FB", 77),
        ("Hugo Moura", "Average", "CM", 77),
        ("Sforza", "Average", "CM", 76),
        ("Payet", "Good Midfielder", "AM", 79),
        ("Vegetti", "Average", "ST", 77)
    ],
    "Santos": [
        ("João Paulo", "Average", "GK", 77),
        ("Joaquim", "Average", "CB", 76),
        ("Gil", "Average", "CB", 76),
        ("Escobar", "Average", "FB", 76),
        ("Diego Pituca", "Average", "CM", 77),
        ("Giuliano", "Average", "AM", 77),
        ("Otero", "Average", "W", 77),
        ("Guilherme", "Average", "ST", 76)
    ],
    "Athletico Paranaense": [
        ("Bento", "Good Goalkeeper", "GK", 82),
        ("Thiago Heleno", "Average", "CB", 77),
        ("Fernando", "Average", "CM", 78)
    ],
    "Criciuma": [
        ("Gustavo", "Average", "GK", 75),
        ("Rodrigo", "Average", "CB", 75),
        ("Marquinhos Gabriel", "Average", "AM", 75)
    ],
    "Juventude": [
        ("Gabriel", "Average", "GK", 75),
        ("Rodrigo Sam", "Average", "CB", 75),
        ("Nenê", "Average", "AM", 76)
    ],
    "Vitoria": [
        ("Lucas Arcanjo", "Average", "GK", 75),
        ("Zé Marcos", "Average", "CB", 74)
    ],
    "Atletico Goianiense": [
        ("Ronaldo", "Average", "GK", 74),
        ("Alix", "Average", "CB", 73)
    ],
    "Cuiaba": [
        ("Walter", "Average", "GK", 75),
        ("Marllon", "Average", "CB", 75)
    ],

    # -----------------------------------------------------------------
    # Argentine Primera
    # -----------------------------------------------------------------
    "Boca Juniors": [
        ("Sergio Romero", "Good Goalkeeper", "GK", 81),
        ("Marcos Diaz", "Average", "GK", 75),
        ("Marcos Rojo", "Average", "CB", 78),
        ("Jorge Figal", "Average", "CB", 77),
        ("Frank Fabra", "Average", "FB", 76),
        ("Luis Advíncula", "Average", "FB", 77),
        ("Alan Varela", "Good Midfielder", "DM", 80),
        ("Pol Fernandez", "Average", "CM", 78),
        ("Edinson Cavani", "Good Striker", "ST", 80),
        ("Darío Benedetto", "Average", "ST", 77)
    ],
    "River Plate": [
        ("Franco Armani", "Good Goalkeeper", "GK", 82),
        ("Jeremías Ledesma", "Average", "GK", 76),
        ("Jonatan Maidana", "Average", "CB", 78),
        ("Paulo Díaz", "Average", "CB", 78),
        ("Milton Casco", "Average", "FB", 77),
        ("Enzo Díaz", "Average", "FB", 76),
        ("Enzo Pérez", "Good Midfielder", "CM", 79),
        ("Rodrigo Villagra", "Average", "DM", 77),
        ("Ignacio Fernández", "Good Midfielder", "AM", 80),
        ("Esequiel Barco", "Average", "W", 78),
        ("Miguel Borja", "Good Striker", "ST", 80)
    ],
    "Racing Club": [
        ("Gabriel Arias", "Good Goalkeeper", "GK", 80),
        ("Leonardo Sigali", "Average", "CB", 78),
        ("Gabriel Rojas", "Average", "FB", 77),
        ("Aníbal Moreno", "Average", "CM", 78),
        ("Juan Fernando Quintero", "Good Midfielder", "AM", 81),
        ("Adrien Martínez", "Average", "ST", 77),
        ("Maximiliano Romero", "Average", "ST", 76)
    ],
    "Independiente": [
        ("Rodrigo Rey", "Average", "GK", 78),
        ("Joaquín Laso", "Average", "CB", 77),
        ("Iván Marcone", "Average", "DM", 78),
        ("Federico Mancuello", "Average", "AM", 77),
        ("Gabriel Ávalos", "Average", "ST", 77)
    ],
    "San Lorenzo": [
        ("Augusto Batalla", "Average", "GK", 78),
        ("Gonzalo Luján", "Average", "CB", 77),
        ("Malcom Braida", "Average", "FB", 76),
        ("Elián Irala", "Average", "CM", 77),
        ("Nahuel Barrios", "Average", "W", 76)
    ],
    "Estudiantes": [
        ("Mansilla", "Average", "GK", 77),
        ("Santiago Núñez", "Average", "CB", 77),
        ("Mauro Boselli", "Good Striker", "ST", 78)
    ],
    "Talleres": [
        ("Guido Herrera", "Good Goalkeeper", "GK", 79),
        ("Klaus", "Average", "CB", 77),
        ("Rodrigo Garro", "Good Midfielder", "AM", 80)
    ],
    "Vélez Sarsfield": [
        ("Leonardo Burián", "Average", "GK", 77),
        ("Braian Romero", "Average", "ST", 77)
    ],
    "Lanús": [
        ("Alan Aguerre", "Average", "GK", 76),
        ("Lautaro Acosta", "Average", "W", 77)
    ],
    "Newell's Old Boys": [
        ("Lucas Hoyos", "Average", "GK", 76),
        ("Maxi Rodríguez", "Average", "AM", 76)
    ],
    "Huracán": [
        ("Hernán Galíndez", "Average", "GK", 76),
        ("Cecilio Domínguez", "Average", "AM", 77)
    ],
    "Defensa y Justicia": [
        ("Ezequiel Unsain", "Average", "GK", 76),
        ("Adonis Frías", "Average", "CB", 76)
    ],
    "Gimnasia": [
        ("Insfrán", "Average", "GK", 75),
        ("Leandro Contín", "Average", "ST", 75)
    ],

    # -----------------------------------------------------------------
    # J-League (Japan)
    # -----------------------------------------------------------------
    "Vissel Kobe": [
        ("Daiya Maekawa", "Average", "GK", 76),
        ("Yoshinori Muto", "Average", "ST", 77),
        ("Andres Iniesta", "Good Midfielder", "AM", 81),
        ("Yuki Soma", "Average", "W", 77),
        ("Daiju Sasaki", "Average", "CB", 76)
    ],
    "Kashima Antlers": [
        ("Tomoki Hayakawa", "Average", "GK", 76),
        ("Yuma Suzuki", "Average", "ST", 77),
        ("Kento Misao", "Average", "CB", 76),
        ("Ryuta Koike", "Average", "FB", 76)
    ],
    "Cerezo Osaka": [
        ("Kim Jin-hyeon", "Average", "GK", 78),
        ("Bruno Mendes", "Good Striker", "ST", 78),
        ("Shinji Kagawa", "Average", "AM", 77)
    ],
    "Yokohama F. Marinos": [
        ("Park Il-gyu", "Average", "GK", 76),
        ("Anderson Lopes", "Good Striker", "ST", 79),
        ("Yan Matheus", "Average", "W", 77)
    ],
    "Urawa Red Diamonds": [
        ("Nishikawa", "Average", "GK", 76),
        ("Koroki", "Average", "ST", 76)
    ],
    "FC Tokyo": [
        ("Hayashi", "Average", "GK", 75),
        ("Diego Oliveira", "Average", "ST", 76)
    ],
    "Gamba Osaka": [
        ("Ichikawa", "Average", "GK", 75),
        ("Wellington Silva", "Average", "W", 77)
    ],
    "Sanfrecce Hiroshima": [
        ("Hayashi", "Average", "GK", 75),
        ("Anderson Patric", "Average", "ST", 76)
    ],
    "Nagoya Grampus": [
        ("Mitchell Langerak", "Average", "GK", 77),
        ("Mateus Castro", "Average", "W", 76)
    ],
    "Kawasaki Frontale": [
        ("Jung Sung-ryong", "Average", "GK", 76),
        ("Leandro Damião", "Good Striker", "ST", 78),
        ("Tatsuya Ito", "Average", "W", 76)
    ],
    "JEF United": [
        ("Yoshinori Suzuki", "Average", "GK", 74)
    ],
    "Albirex Niigata": [
        ("Koto Abe", "Average", "GK", 74)
    ],
    "Tokyo Verdy": [
        ("Matheus Vidotto", "Average", "GK", 75)
    ],
    "Shonan Bellmare": [
        ("Kim Gun-hee", "Average", "GK", 74)
    ],
    "Avispa Fukuoka": [
        ("Takumi Nagaishi", "Average", "GK", 74)
    ],

    # -----------------------------------------------------------------
    # A-League (Australia)
    # -----------------------------------------------------------------
    "Melbourne City": [
        ("Tom Glover", "Average", "GK", 76),
        ("Valon Berisha", "Good Midfielder", "AM", 79),
        ("Jamie Maclaren", "Good Striker", "ST", 79)
    ],
    "Melbourne Victory": [
        ("Paul Izzo", "Average", "GK", 75),
        ("Roderick Miranda", "Average", "CB", 75),
        ("Bruno Fornaroli", "Average", "ST", 76)
    ],
    "Sydney FC": [
        ("Andrew Redmayne", "Average", "GK", 75),
        ("Rhyan Grant", "Average", "FB", 75),
        ("Joe Lolley", "Average", "W", 76)
    ],
    "Western Sydney Wanderers": [
        ("Lawrence Thomas", "Average", "GK", 75),
        ("Lachlan Brook", "Average", "W", 75)
    ],
    "Western United": [
        ("Jamie Young", "Average", "GK", 75),
        ("Aleksandar Prijovic", "Average", "ST", 76)
    ],
    "Brisbane Roar": [
        ("Macklin Freke", "Average", "GK", 75)
    ],
    "Adelaide United": [
        ("Joe Gauci", "Average", "GK", 75),
        ("Craig Goodwin", "Good Midfielder", "W", 78)
    ],
    "Newcastle Jets": [
        ("Jack Duncan", "Average", "GK", 74)
    ],
    "Macarthur FC": [
        ("Filip Kurto", "Average", "GK", 75),
        ("Ulises Dávila", "Average", "AM", 76)
    ],
    "Central Coast Mariners": [
        ("Danny Vukovic", "Average", "GK", 75)
    ],
    "Wellington Phoenix": [
        ("Alex Paulsen", "Average", "GK", 75),
        ("David Ball", "Average", "ST", 75)
    ],
    "Perth Glory": [
        ("Cameron Cook", "Average", "GK", 75)
    ],
    "Auckland FC": [
        ("Alex Paulsen", "Average", "GK", 75)
    ],

    # -----------------------------------------------------------------
    # Saudi Pro League
    # -----------------------------------------------------------------
    "Al Hilal": [
        ("Yassine Bounou", "Good Goalkeeper", "GK", 85),
        ("Mohammed Al Owais", "Average", "GK", 75),
        ("Kalidou Koulibaly", "Good Defender", "CB", 84),
        ("Callejo", "Average", "CB", 76),
        ("Yasser Al-Shahrani", "Average", "FB", 76),
        ("Renan Lodi", "Average", "FB", 77),
        ("Rúben Neves", "Good Midfielder", "CM", 84),
        ("Sergej Milinkovic-Savic", "Good Midfielder", "CM", 84),
        ("Neymar", "Good Midfielder", "W", 88),
        ("Aleksandar Mitrovic", "Good Striker", "ST", 84),
        ("Malcom", "Good Midfielder", "W", 82)
    ],
    "Al Nassr": [
        ("David Ospina", "Good Goalkeeper", "GK", 81),
        ("Nawaf Al-Aqidi", "Average", "GK", 75),
        ("Aymeric Laporte", "Good Defender", "CB", 85),
        ("Abdulelah Al-Amri", "Average", "CB", 77),
        ("Sultan Al-Ghannam", "Average", "FB", 76),
        ("Alex Telles", "Average", "FB", 78),
        ("Marcelo Brozovic", "Good Midfielder", "DM", 83),
        ("Otavio", "Good Midfielder", "CM", 81),
        ("Sadio Mane", "Good Midfielder", "W", 84),
        ("Anderson Talisca", "Good Midfielder", "AM", 81),
        ("Cristiano Ronaldo", "Good Striker", "ST", 87)
    ],
    "Al Ittihad": [
        ("Marcelo Grohe", "Good Goalkeeper", "GK", 81),
        ("Ahmed Hegazi", "Average", "CB", 78),
        ("Hassan Kadesh", "Average", "CB", 76),
        ("Madallah Al-Olayan", "Average", "FB", 76),
        ("Saad Al-Mousa", "Average", "FB", 75),
        ("N'Golo Kante", "Good Midfielder", "DM", 84),
        ("Fabinho", "Good Midfielder", "DM", 84),
        ("Jota", "Average", "W", 77),
        ("Romarinho", "Average", "W", 77),
        ("Karim Benzema", "Good Striker", "ST", 87),
        ("Abderrazak Hamdallah", "Good Striker", "ST", 82)
    ],
    "Al Ahli": [
        ("Edouard Mendy", "Good Goalkeeper", "GK", 82),
        ("Abdullah Al-Mayouf", "Average", "GK", 75),
        ("Roger Ibanez", "Good Defender", "CB", 82),
        ("Ali Majrashi", "Average", "CB", 75),
        ("Yasir Al-Shahrani", "Average", "FB", 76),
        ("Allan Saint-Maximin", "Good Midfielder", "W", 80),
        ("Frank Kessie", "Good Midfielder", "CM", 82),
        ("Roberto Firmino", "Good Midfielder", "AM", 82),
        ("Riyad Mahrez", "Good Midfielder", "W", 84),
        ("Gabri Veiga", "Average", "AM", 78),
        ("Firas Al-Buraikan", "Good Striker", "ST", 79)
    ],
    "Al Shabab": [
        ("Kim Seung-gyu", "Average", "GK", 77),
        ("Hassan Tambakti", "Average", "CB", 76),
        ("Husain Al-Monassar", "Average", "FB", 75),
        ("Gustavo Cuéllar", "Average", "CM", 78),
        ("Éver Banega", "Good Midfielder", "AM", 79),
        ("Fahad Al-Muwallad", "Average", "W", 75),
        ("Habib Diallo", "Average", "ST", 77)
    ],
    "Al Ettifaq": [
        ("Paulo Victor", "Average", "GK", 76),
        ("Jackson Porozo", "Average", "CB", 76),
        ("Marcelo Meli", "Average", "CM", 75),
        ("Georginio Wijnaldum", "Good Midfielder", "CM", 80),
        ("Vitinho", "Good Midfielder", "AM", 78),
        ("Moussa Marega", "Average", "ST", 78)
    ],
    "Al Qadisiyah": [
        ("Cata Diaz", "Average", "GK", 75),
        ("Giovani Lo Celso", "Good Midfielder", "AM", 81),
        ("Nacho", "Good Defender", "CB", 80)
    ],
    "Al Fayha": [
        ("Stojkovic", "Average", "GK", 75),
        ("Sakala", "Average", "W", 76)
    ],
    "Al Wehda": [
        ("Munir", "Average", "GK", 75),
        ("Hellas", "Average", "ST", 75)
    ],
    "Damac": [
        ("Moustapha Niasse", "Average", "ST", 75)
    ],

    # -----------------------------------------------------------------
    # European national teams
    # -----------------------------------------------------------------
    "France": [
        ("Mike Maignan", "Good Goalkeeper", "GK", 86),
        ("Brice Samba", "Average", "GK", 78),
        ("Theo Hernandez", "Good Defender", "FB", 85),
        ("Dayot Upamecano", "Good Defender", "CB", 85),
        ("William Saliba", "Good Defender", "CB", 86),
        ("Ibrahima Konate", "Good Defender", "CB", 84),
        ("Jules Kounde", "Good Defender", "CB", 84),
        ("Eduardo Camavinga", "Good Midfielder", "CM", 83),
        ("Aurelien Tchouameni", "Good Midfielder", "DM", 84),
        ("Adrien Rabiot", "Good Midfielder", "CM", 82),
        ("Antoine Griezmann", "Good Midfielder", "AM", 86),
        ("Ousmane Dembele", "Good Midfielder", "W", 84),
        ("Kylian Mbappe", "Good Striker", "ST", 92),
        ("Randal Kolo Muani", "Good Striker", "ST", 82),
        ("Marcus Thuram", "Good Striker", "ST", 82),
        ("Olivier Giroud", "Good Striker", "ST", 82)
    ],
    "England": [
        ("Jordan Pickford", "Good Goalkeeper", "GK", 83),
        ("Aaron Ramsdale", "Average", "GK", 79),
        ("John Stones", "Good Defender", "CB", 85),
        ("Harry Maguire", "Average", "CB", 80),
        ("Marc Guehi", "Good Defender", "CB", 82),
        ("Luke Shaw", "Good Defender", "FB", 82),
        ("Trent Alexander-Arnold", "Good Defender", "FB", 86),
        ("Declan Rice", "Good Midfielder", "DM", 86),
        ("Jude Bellingham", "Good Midfielder", "AM", 88),
        ("Phil Foden", "Good Midfielder", "W", 86),
        ("Bukayo Saka", "Good Midfielder", "W", 87),
        ("Cole Palmer", "Good Midfielder", "AM", 84),
        ("Marcus Rashford", "Good Striker", "W", 85),
        ("Harry Kane", "Good Striker", "ST", 91)
    ],
    "Spain": [
        ("Unai Simon", "Good Goalkeeper", "GK", 84),
        ("David Raya", "Good Goalkeeper", "GK", 84),
        ("Dani Carvajal", "Good Defender", "FB", 84),
        ("Robin Le Normand", "Good Defender", "CB", 83),
        ("Aymeric Laporte", "Good Defender", "CB", 85),
        ("Nacho", "Good Defender", "CB", 80),
        ("Alejandro Balde", "Average", "FB", 80),
        ("Rodri", "Good Midfielder", "DM", 89),
        ("Pedri", "Good Midfielder", "AM", 85),
        ("Gavi", "Good Midfielder", "CM", 83),
        ("Dani Olmo", "Good Midfielder", "AM", 82),
        ("Nico Williams", "Good Midfielder", "W", 84),
        ("Lamine Yamal", "Promising", "W", 81),
        ("Alvaro Morata", "Good Striker", "ST", 83)
    ],
    "Germany": [
        ("Manuel Neuer", "Good Goalkeeper", "GK", 87),
        ("Marc-Andre ter Stegen", "Good Goalkeeper", "GK", 88),
        ("Antonio Rudiger", "Good Defender", "CB", 86),
        ("Jonathan Tah", "Good Defender", "CB", 86),
        ("Matthias Ginter", "Good Defender", "CB", 82),
        ("David Raum", "Average", "FB", 80),
        ("Joshua Kimmich", "Good Midfielder", "DM", 87),
        ("Leon Goretzka", "Good Midfielder", "CM", 84),
        ("Ilkay Gundogan", "Good Midfielder", "CM", 84),
        ("Jamal Musiala", "Good Midfielder", "AM", 87),
        ("Leroy Sane", "Good Midfielder", "W", 85),
        ("Florian Wirtz", "Good Midfielder", "AM", 86),
        ("Kai Havertz", "Average", "AM", 82),
        ("Niclas Fullkrug", "Good Striker", "ST", 82)
    ],
    "Italy": [
        ("Gianluigi Donnarumma", "Good Goalkeeper", "GK", 88),
        ("Alex Meret", "Average", "GK", 80),
        ("Giovanni Di Lorenzo", "Average", "FB", 79),
        ("Alessandro Bastoni", "Good Defender", "CB", 85),
        ("Francesco Acerbi", "Good Defender", "CB", 84),
        ("Alessio Romagnoli", "Average", "CB", 81),
        ("Giovanni Scalvini", "Average", "CB", 79),
        ("Federico Dimarco", "Good Defender", "FB", 82),
        ("Nicolo Barella", "Good Midfielder", "CM", 85),
        ("Jorginho", "Average", "DM", 80),
        ("Marco Verratti", "Good Midfielder", "CM", 83),
        ("Federico Chiesa", "Good Midfielder", "W", 83),
        ("Ciro Immobile", "Good Striker", "ST", 82),
        ("Gianluca Scamacca", "Average", "ST", 79)
    ],
    "Portugal": [
        ("Diogo Costa", "Good Goalkeeper", "GK", 84),
        ("Rui Patricio", "Good Goalkeeper", "GK", 83),
        ("Ruben Dias", "Good Defender", "CB", 87),
        ("Pepe", "Average", "CB", 80),
        ("Nuno Mendes", "Good Defender", "FB", 84),
        ("Joao Cancelo", "Good Defender", "FB", 85),
        ("Bruno Fernandes", "Good Midfielder", "AM", 87),
        ("Bernardo Silva", "Good Midfielder", "AM", 87),
        ("Vitinha", "Good Midfielder", "CM", 84),
        ("Rafael Leao", "Good Midfielder", "W", 86),
        ("Pedro Neto", "Good Midfielder", "W", 82),
        ("Diogo Jota", "Average", "W", 82),
        ("Cristiano Ronaldo", "Good Striker", "ST", 87),
        ("Goncalo Ramos", "Good Striker", "ST", 82)
    ],
    "Netherlands": [
        ("Bart Verbruggen", "Average", "GK", 80),
        ("Justin Bijlow", "Average", "GK", 80),
        ("Virgil van Dijk", "Good Defender", "CB", 88),
        ("Stefan de Vrij", "Good Defender", "CB", 84),
        ("Matthijs de Ligt", "Good Defender", "CB", 85),
        ("Nathan Ake", "Good Defender", "FB", 82),
        ("Denzel Dumfries", "Average", "FB", 80),
        ("Frenkie de Jong", "Good Midfielder", "CM", 85),
        ("Tijjani Reijnders", "Good Midfielder", "CM", 82),
        ("Cody Gakpo", "Average", "W", 81),
        ("Steven Bergwijn", "Average", "W", 80),
        ("Memphis Depay", "Average", "ST", 80),
        ("Xavi Simons", "Good Midfielder", "AM", 84)
    ],
    "Belgium": [
        ("Koen Casteels", "Good Goalkeeper", "GK", 81),
        ("Matz Sels", "Average", "GK", 79),
        ("Toby Alderweireld", "Good Defender", "CB", 83),
        ("Jan Vertonghen", "Good Defender", "CB", 82),
        ("Arthur Theate", "Average", "CB", 79),
        ("Timothy Castagne", "Average", "FB", 79),
        ("Youri Tielemans", "Average", "CM", 80),
        ("Axel Witsel", "Average", "CM", 80),
        ("Kevin De Bruyne", "Good Midfielder", "AM", 90),
        ("Jérémy Doku", "Average", "W", 81),
        ("Leandro Trossard", "Good Midfielder", "W", 82),
        ("Romelu Lukaku", "Good Striker", "ST", 82),
        ("Lois Openda", "Good Striker", "ST", 82)
    ],
    "Argentina": [
        ("Emiliano Martinez", "Good Goalkeeper", "GK", 85),
        ("Franco Armani", "Good Goalkeeper", "GK", 82),
        ("Cristian Romero", "Good Defender", "CB", 85),
        ("Lisandro Martinez", "Good Defender", "CB", 84),
        ("Nicolas Otamendi", "Good Defender", "CB", 84),
        ("Nahuel Molina", "Average", "FB", 80),
        ("Marcos Acuna", "Average", "FB", 79),
        ("Rodrigo De Paul", "Good Midfielder", "CM", 83),
        ("Enzo Fernandez", "Good Midfielder", "CM", 84),
        ("Alexis Mac Allister", "Good Midfielder", "CM", 84),
        ("Giovani Lo Celso", "Good Midfielder", "AM", 81),
        ("Lionel Messi", "Good Midfielder", "W", 90),
        ("Lautaro Martinez", "Good Striker", "ST", 88),
        ("Julian Alvarez", "Good Striker", "ST", 84),
        ("Emi Martinez", "Good Goalkeeper", "GK", 86)
    ],
    "Brazil": [
        ("Alisson Becker", "Good Goalkeeper", "GK", 89),
        ("Ederson Moraes", "Good Goalkeeper", "GK", 87),
        ("Marquinhos", "Good Defender", "CB", 87),
        ("Eder Militao", "Good Defender", "CB", 85),
        ("Gabriel Magalhaes", "Good Defender", "CB", 85),
        ("Thiago Silva", "Good Defender", "CB", 85),
        ("Alex Sandro", "Average", "FB", 79),
        ("Wendell", "Average", "FB", 77),
        ("Casemiro", "Good Midfielder", "DM", 86),
        ("Bruno Guimaraes", "Good Midfielder", "CM", 86),
        ("Lucas Paqueta", "Good Midfielder", "AM", 84),
        ("Raphinha", "Good Midfielder", "W", 84),
        ("Vinicius Junior", "Good Midfielder", "W", 89),
        ("Rodrygo", "Good Midfielder", "W", 85),
        ("Gabriel Jesus", "Good Striker", "ST", 84),
        ("Richarlison", "Good Striker", "ST", 82)
    ],
    "Uruguay": [
        ("Sergio Rochet", "Average", "GK", 78),
        ("Fernando Muslera", "Good Goalkeeper", "GK", 82),
        ("Jose Gimenez", "Good Defender", "CB", 84),
        ("Diego Godin", "Average", "CB", 80),
        ("Ronald Araujo", "Good Defender", "CB", 85),
        ("Mathias Olivera", "Average", "FB", 78),
        ("Matias Vina", "Average", "FB", 77),
        ("Federico Valverde", "Good Midfielder", "CM", 86),
        ("Rodrigo Bentancur", "Good Midfielder", "CM", 84),
        ("Lucas Torreira", "Good Midfielder", "DM", 81),
        ("Giorgian De Arrascaeta", "Good Midfielder", "AM", 83),
        ("Federico Magallanes", "Average", "AM", 78),
        ("Darwin Nunez", "Good Striker", "ST", 84),
        ("Luis Suarez", "Average", "ST", 80)
    ],
    "Colombia": [
        ("David Ospina", "Good Goalkeeper", "GK", 81),
        ("Camilo Vargas", "Average", "GK", 77),
        ("Yerry Mina", "Average", "CB", 80),
        ("Davinson Sanchez", "Good Defender", "CB", 82),
        ("Johan Mojica", "Average", "FB", 78),
        ("Daniel Munoz", "Average", "FB", 78),
        ("Wilmar Barrios", "Average", "CM", 79),
        ("Matheus Uribe", "Average", "CM", 78),
        ("James Rodriguez", "Good Midfielder", "AM", 81),
        ("Luis Diaz", "Average", "W", 83),
        ("Raphael Borre", "Average", "ST", 78),
        ("Miguel Borja", "Good Striker", "ST", 80)
    ],
    "USA": [
        ("Matt Turner", "Average", "GK", 78),
        ("Ethan Horvath", "Average", "GK", 75),
        ("Sergiño Dest", "Average", "FB", 78),
        ("Antonee Robinson", "Average", "FB", 80),
        ("Tim Ream", "Average", "CB", 78),
        ("Chris Richards", "Average", "CB", 78),
        ("Tyler Adams", "Good Midfielder", "DM", 81),
        ("Yunus Musah", "Average", "CM", 78),
        ("Giovanni Reyna", "Average", "AM", 78),
        ("Christian Pulisic", "Good Midfielder", "W", 83),
        ("Timothy Weah", "Average", "W", 78),
        ("Folarin Balogun", "Promising", "ST", 79),
        ("Ricardo Pepi", "Promising", "ST", 76)
    ],
    "Mexico": [
        ("Guillermo Ochoa", "Good Goalkeeper", "GK", 80),
        ("Luis Angel Malagon", "Average", "GK", 76),
        ("Cesar Montes", "Average", "CB", 78),
        ("Johan Vasquez", "Average", "CB", 77),
        ("Jesus Gallardo", "Average", "FB", 77),
        ("Kevin Alvarez", "Average", "FB", 76),
        ("Edson Alvarez", "Good Midfielder", "DM", 82),
        ("Luis Chavez", "Average", "CM", 78),
        ("Hector Herrera", "Good Midfielder", "CM", 80),
        ("Hirving Lozano", "Average", "W", 80),
        ("Alexis Vega", "Average", "W", 78),
        ("Santiago Gimenez", "Good Striker", "ST", 83),
        ("Memo Ochoa", "Average", "GK", 80)
    ],
    "Japan": [
        ("Zion Suzuki", "Average", "GK", 77),
        ("Daniel Schmidt", "Average", "GK", 76),
        ("Maya Yoshida", "Good Defender", "CB", 80),
        ("Takehiro Tomiyasu", "Average", "FB", 80),
        ("Hiroki Ito", "Average", "CB", 80),
        ("Yuto Nagatomo", "Average", "FB", 75),
        ("Wataru Endo", "Good Midfielder", "DM", 82),
        ("Hidemasa Morita", "Average", "CM", 78),
        ("Takefusa Kubo", "Good Midfielder", "W", 82),
        ("Kaoru Mitoma", "Good Midfielder", "W", 83),
        ("Daichi Kamada", "Average", "AM", 79),
        ("Ayase Ueda", "Good Striker", "ST", 78)
    ],
    "South Korea": [
        ("Kim Seung-gyu", "Average", "GK", 78),
        ("Jo Hyeon-woo", "Average", "GK", 78),
        ("Kim Min-jae", "Good Defender", "CB", 86),
        ("Kim Young-gwon", "Average", "CB", 77),
        ("Kim Jin-su", "Average", "FB", 76),
        ("Son Heung-min", "Good Striker", "W", 88),
        ("Lee Kang-in", "Good Midfielder", "AM", 82),
        ("Hwang Hee-chan", "Average", "W", 80),
        ("Hwang Ui-jo", "Average", "ST", 76),
        ("Cho Gue-sung", "Average", "ST", 76),
        ("Hwang In-beom", "Average", "CM", 79)
    ],
    "Morocco": [
        ("Yassine Bounou", "Good Goalkeeper", "GK", 85),
        ("Munir El Kajoui", "Average", "GK", 76),
        ("Achraf Hakimi", "Good Defender", "FB", 84),
        ("Nayef Aguerd", "Good Defender", "CB", 81),
        ("Romain Saiss", "Average", "CB", 78),
        ("Noussair Mazraoui", "Average", "FB", 80),
        ("Sofyan Amrabat", "Good Midfielder", "DM", 82),
        ("Azzedine Ounahi", "Average", "CM", 78),
        ("Hakim Ziyech", "Good Midfielder", "W", 80),
        ("Sofiane Boufal", "Average", "W", 78),
        ("Youssef En-Nesyri", "Good Striker", "ST", 81)
    ],
    "Senegal": [
        ("Edouard Mendy", "Good Goalkeeper", "GK", 82),
        ("Kalidou Koulibaly", "Good Defender", "CB", 84),
        ("Abdou Diallo", "Average", "CB", 77),
        ("Sadio Mane", "Good Midfielder", "W", 84),
        ("Ismaila Sarr", "Average", "W", 80),
        ("Habib Diallo", "Average", "ST", 77),
        ("Boulaye Dia", "Average", "ST", 77)
    ],
    "Nigeria": [
        ("Stanley Nwabali", "Average", "GK", 76),
        ("William Troost-Ekong", "Average", "CB", 78),
        ("Semi Ajayi", "Average", "CB", 76),
        ("Calvin Bassey", "Average", "CB", 79),
        ("Zaidu Sanusi", "Average", "FB", 76),
        ("Wilfred Ndidi", "Good Midfielder", "DM", 80),
        ("Joe Aribo", "Average", "CM", 78),
        ("Moses Simon", "Average", "W", 79),
        ("Ademola Lookman", "Good Midfielder", "W", 82),
        ("Victor Osimhen", "Good Striker", "ST", 86)
    ],
    "Egypt": [
        ("Mohamed El Shenawy", "Average", "GK", 78),
        ("Ahmed Hegazi", "Average", "CB", 78),
        ("Mohamed Salah", "Good Midfielder", "W", 87),
        ("Mahmoud Trezeguet", "Average", "W", 78),
        ("Mostafa Mohamed", "Average", "ST", 78),
        ("Omar Marmoush", "Good Striker", "ST", 81)
    ],
    "Ghana": [
        ("Lawrence Ati-Zigi", "Average", "GK", 76),
        ("Mohammed Kudus", "Good Midfielder", "AM", 82),
        ("Thomas Partey", "Good Midfielder", "DM", 83),
        ("Antoine Semenyo", "Average", "W", 78),
        ("Ibrahim Ayew", "Average", "W", 76)
    ],
    "Ivory Coast": [
        ("Yahia Fofana", "Average", "GK", 76),
        ("Simon Deli", "Average", "CB", 77),
        ("Serge Aurier", "Average", "FB", 78),
        ("Franck Kessie", "Good Midfielder", "CM", 82),
        ("Seko Fofana", "Good Midfielder", "CM", 82),
        ("Nicolas Pepe", "Average", "W", 78),
        ("Sebastien Haller", "Good Striker", "ST", 81)
    ],
    "Cameroon": [
        ("Andre Onana", "Good Goalkeeper", "GK", 84),
        ("Bryan Mbeumo", "Average", "W", 80),
        ("Karl Toko Ekambi", "Average", "W", 78),
        ("Vincent Aboubakar", "Average", "ST", 78)
    ],
    "Australia": [
        ("Mat Ryan", "Average", "GK", 79),
        ("Aaron Mooy", "Average", "CM", 76),
        ("Tom Rogic", "Average", "AM", 76),
        ("Mathew Leckie", "Average", "W", 76),
        ("Cameron Burgess", "Average", "CB", 75),
        ("Ajdin Hrustic", "Average", "CM", 76),
        ("Harry Souttar", "Average", "CB", 78)
    ],
    "South Africa": [
        ("Ronwen Williams", "Average", "GK", 78),
        ("Themba Zwane", "Average", "AM", 76),
        ("Percy Tau", "Average", "W", 76)
    ],
    "Saudi Arabia": [
        ("Mohammed Al Owais", "Average", "GK", 75),
        ("Salman Al Faraj", "Average", "CM", 75)
    ],
    "Iran": [
        ("Alireza Beiranvand", "Average", "GK", 75),
        ("Sardar Azmoun", "Good Striker", "ST", 78)
    ],
    "Qatar": [
        ("Saad Al Sheeb", "Average", "GK", 75),
        ("Almoez Ali", "Average", "ST", 76),
        ("Akram Afif", "Good Midfielder", "W", 80)
    ],
    "Iraq": [
        ("Jalal Hassan", "Average", "GK", 75),
        ("Mohanad Ali", "Average", "ST", 76)
    ],
    "Uzbekistan": [
        ("Eldor Shomurodov", "Average", "ST", 76)
    ],
    "India": [
        ("Gurpreet Singh Sandhu", "Average", "GK", 73),
        ("Sunil Chhetri", "Average", "ST", 73)
    ],
    "Thailand": [
        ("Chanathip Songkrasin", "Average", "AM", 75)
    ],
    "Vietnam": [
        ("Nguyen Cong Phuong", "Average", "ST", 73)
    ],
    "China": [
        ("Wu Lei", "Average", "ST", 75)
    ],
    "New Zealand": [
        ("Stefan Marinovic", "Average", "GK", 73),
        ("Chris Wood", "Average", "ST", 75)
    ],
    "Jamaica": [
        ("Andre Blake", "Good Goalkeeper", "GK", 81),
        ("Michail Antonio", "Average", "ST", 78)
    ],
    "Costa Rica": [
        ("Keylor Navas", "Good Goalkeeper", "GK", 85),
        ("Joel Campbell", "Average", "W", 76)
    ],
    "Panama": [
        ("Luis Mejía", "Average", "GK", 73)
    ],
    "Canada": [
        ("Milan Borjan", "Average", "GK", 74),
        ("Alphonso Davies", "Good Defender", "FB", 85),
        ("Jonathan David", "Good Striker", "ST", 83),
        ("Cyle Larin", "Average", "ST", 76)
    ],

    # -----------------------------------------------------------------
    # Smaller-league club sides
    # -----------------------------------------------------------------
    "York City": [
        ("Ashley Maynard-Brewer", "Average", "GK", 67),
        ("Malachi Fagan-Walcott", "Defender", "CB", 70),
        ("Alex Whittle", "Defender", "CB", 68),
        ("Lanre Oyebanjo", "Defender", "LB", 67),
        ("Lewis Maloney", "Defender", "RB", 66),
        ("Alex Hunt", "Average", "CM", 70),
        ("Ollie Pearce", "Good Striker", "ST", 72),
        ("Dipo Akinyemi", "Good Striker", "ST", 72)
    ],
    "Rochdale": [
        ("Oliver Whatmuff", "Average", "GK", 68),
        ("Kyron Gordon", "Defender", "CB", 70),
        ("Tobias Adebayo-Rowling", "Defender", "LB", 68),
        ("Aaron Morley", "Average", "CM", 70),
        ("Emmanuel Dieseruvwe", "Good Striker", "ST", 72),
        ("Ian Henderson", "Good Striker", "ST", 71)
    ],
    "Wrexham": [
        ("Ben Foster", "Average", "GK", 73),
        ("James McClean", "Average", "W", 73),
        ("Aaron Hayden", "Defender", "CB", 70),
        ("Elliott Lee", "Average", "AM", 72),
        ("Paul Mullin", "Good Striker", "ST", 73)
    ],
    "Tunisia": [
        ("Ferjani Sassi", "Average", "CM", 73),
        ("Ben Romdhane", "Average", "AM", 75),
        ("Mohamed Ali Laïdouni", "Average", "CM", 74),
        ("Wahbi Khazri", "Good Midfielder", "W", 78),
        ("Youssef Msakni", "Average", "AM", 76)
    ],
    "Algeria": [
        ("Donovan Mandanda", "Good Goalkeeper", "GK", 80),
        ("Moncef Toulette", "Average", "CB", 73),
        ("Riyad Mahrez", "Good Midfielder", "W", 84),
        ("Islam Slimani", "Good Striker", "ST", 77),
        ("Baghdad Bounedjah", "Average", "ST", 76),
        ("Aissa Bennaceur", "Average", "CM", 78)
    ],
    "Mali": [
        ("Amadou Haidara", "Average", "CM", 76),
        ("Yves Bissouma", "Good Midfielder", "DM", 81)
    ],
    "Equatorial Guinea": [
        ("Felipe Ovono", "Average", "GK", 70),
        ("Emile Nsue", "Average", "FB", 73),
        ("Pedro Obiang", "Average", "CM", 72)
    ],
    "Gabon": [
        ("Pierre-Emerick Aubameyang", "Good Striker", "ST", 82),
        ("David Bouanga", "Average", "W", 76),
        (" la lund", "Average", "CM", 72)
    ],
    "SC Braga": [
        ("Matheus", "Average", "GK", 76),
        ("Niakaté", "Average", "CB", 77),
        ("Braga", "Average", "FB", 75),
        ("Ricardo Horta", "Good Midfielder", "W", 80),
        ("El Ouazzani", "Average", "ST", 76)
    ],
    "Vitoria SC": [
        ("Vitoria", "Average", "ST", 75)
    ],
    "AZ Alkmaar": [
        ("Owusu", "Average", "GK", 75),
        ("AZ", "Average", "ST", 77)
    ],
    "FC Twente": [
        ("Twente", "Average", "ST", 76)
    ],
    "Burkina Faso": [
        ("Traore", "Average", "GK", 70),
        (" la lund", "Average", "ST", 75)
    ],
    "Cape Verde": [
    ],
    "Namibia": [
    ],
    "Zimbabwe": [
    ],
    "Oman": [
    ],
    "Jordan": [
    ],
    "Bahrain": [
    ],
    "UAE": [
    ],
    "Kuwait": [
    ],
    "Kazakhstan": [
    ],
    "Armenia": [
    ],
    "Georgia": [
        ("Khvicha Kvaratskhelia", "Good Midfielder", "W", 84)
    ],
    "Albania": [
    ],
    "North Macedonia": [
        ("N. Macedonia", "Average", "ST", 74)
    ],
    "Montenegro": [
    ],
    "Kosovo": [
    ],
    "Moreirense": [
    ],
    "Rio Ave": [
    ],
    "Sparta Rotterdam": [
        ("S. Rotterdam", "Average", "ST", 76)
    ],
    "Heerenveen": [
    ],
    "Union SG": [
    ],
    "Slavia Prague": [
        ("Slavia", "Average", "ST", 77)
    ],
    "Sparta Prague": [
        ("Sparta", "Average", "ST", 76)
    ],
    "Dinamo Zagreb": [
        ("Dinamo", "Average", "ST", 78)
    ],
    "Olympiacos": [
    ],
    "Panathinaikos": [
    ],
    "PAOK": [
    ],
    "Aberdeen": [
    ],
    "Hearts": [
    ],
    "Hibernian": [
    ],
    "Anderlecht": [
    ],
    "Genk": [
    ],
    "KAA Gent": [
        ("Gent", "Average", "ST", 76)
    ],
    "FC Basel": [
        ("Basel", "Average", "ST", 78)
    ],
    "Young Boys": [
        ("Y. Boys", "Average", "ST", 79)
    ],
    "Red Bull Salzburg": [
        ("Salzburg", "Average", "ST", 80)
    ],
    "Rapid Wien": [
        ("Rapid", "Average", "ST", 77)
    ],
    "Togo": [
    ],
    "Benin": [
    ],
    "Malawi": [
    ],
    "Zambia": [
    ],
    "Indonesia": [
    ],
    "Malaysia": [
    ],
    "Singapore": [
    ],
    "Philippines": [
    ],
    "North Korea": [
        ("N. Korea", "Average", "ST", 71)
    ],
    "Chile": [
        ("Claudio Bravo", "Average", "GK", 78),
        ("Mauricio Isla", "Average", "FB", 75),
        ("Eduardo Vargas", "Average", "W", 76)
    ],
    "Peru": [
        ("Christian Cueva", "Average", "CM", 76),
        ("Gianluca Lapadula", "Average", "ST", 77)
    ],
    "Ecuador": [
        ("Felix Torres", "Average", "GK", 76),
        ("Piero Hincapie", "Good Defender", "CB", 81),
        ("Moises Caidedo", "Good Midfielder", "DM", 84)
    ],
    "Paraguay": [
        ("Miguel Almiron", "Average", "W", 78)
    ],
    "Bolivia": [
    ],
    "Haiti": [
    ],
    "Honduras": [
    ],
    "El Salvador": [
    ],
    "Guatemala": [
    ],
    "Club America": [
    ],
    "Chivas Guadalajara": [
    ],
    "Cruz Azul": [
    ],
    "Tigres UANL": [
    ],
    "Monterrey": [
    ],
    "Pumas UNAM": [
    ],
    "Leon": [
    ],
    "Pachuca": [
    ],
    "Toluca": [
    ],
    "Tijuana": [
    ],
    "Leicester City": [
    ],
    "Leeds United": [
    ],
    "Southampton": [
    ],
    "Norwich City": [
    ],
    "Hull City": [
    ],
    "Coventry City": [
    ],
    "Middlesbrough": [
    ],
    "West Bromwich Albion": [
    ],
    "Stoke City": [
    ],
    "Blackburn Rovers": [
    ],
    "Espanyol": [
    ],
    "Levante": [
    ],
    "Eibar": [
    ],
    "Zaragoza": [
    ],
    "Almeria": [
    ],
    "Burgos": [
    ],
    "Tenerife": [
    ],
    "Malaga": [
    ],
    "Cartagena": [
    ],
    "Hamburg SV": [
    ],
    "Fortuna Dusseldorf": [
    ],
    "Hansa Rostock": [
    ],
    "Karlsruher SC": [
    ],
    "Hannover 96": [
    ],
    "Paderborn": [
    ],
    "Preußen Münster": [
    ],
    "Palermo": [
    ],
    "Sampdoria": [
    ],
    "Bari": [
    ],
    "Cremonese": [
    ],
    "South Tyrol": [
    ],
    "Cosenza": [
    ],
    "Modena": [
    ],
    "Catanzaro": [
    ],
    "Reggiana": [
    ],
    "Auxerre": [
    ],
    "Ajaccio": [
    ],
    "Grenoble": [
    ],
    "Pau": [
    ],
    "Annecy": [
    ],
    "Laval": [
    ],
    "Guingamp": [
    ],
    "Paris FC": [
    ],
    "Rodez": [
    ],
    "Sturm Graz": [
    ],
    "LASK Linz": [
    ],
    "FC Zurich": [
    ],
    "FC Copenhagen": [
    ],
    "FC Midtjylland": [
    ],
    "Malmo FF": [
    ],
    "AIK Stockholm": [
    ],
    "Bodø/Glimt": [
    ],
    "Legia Warsaw": [
    ],
    "Lech Poznan": [
    ],
    "Steaua Bucharest": [
    ],
    "Dinamo Bucharest": [
    ],
    "Hajduk Split": [
    ],
    "Red Star Belgrade": [
    ],
    "FK Sarajevo": [
    ],
    "Dinamo Tbilisi": [
    ],
    "Pyramids FC": [
    ],
    "Al Ahly": [
    ],
    "Zamalek": [
    ],
    "Wydad AC": [
    ],
    "Raja Casablanca": [
    ],
    "Esperance Tunis": [
    ],
    "Mamelodi Sundowns": [
    ],
    "Al Hilal SFC": [
    ],
    "Urawa Reds": [
    ],
    "Jeonbuk Hyundai": [
    ],
    "UlSAN Hyundai": [
    ],
    "Colón": [
    ],
    "Rosario Central": [
    ],
    "Atletico Nacional": [
    ],
    "Millonarios": [
    ],
    "Peñarol": [
    ],
    "Nacional": [
    ],
    "Olimpia": [
    ],
    "Libertad": [
    ],
    "Universitario": [
    ],
    "Alianza Lima": [
    ],
    "Sweden": [
        ("Robin Olsen", "Average", "GK", 79),
        ("Victor Lindelof", "Average", "CB", 80),
        ("Alexander Isak", "Good Striker", "ST", 84),
        ("Viktor Gyokeres", "Good Striker", "ST", 85)
    ],
    "Norway": [
        ("Martin Odegaard", "Good Midfielder", "AM", 87),
        ("Erling Haaland", "Good Striker", "ST", 92)
    ],
    "Denmark": [
        ("Kasper Schmeichel", "Good Goalkeeper", "GK", 84),
        ("Andreas Christensen", "Good Defender", "CB", 83),
        ("Christian Eriksen", "Good Midfielder", "CM", 83),
        ("Rasmus Hojlund", "Average", "ST", 81)
    ],
    "Finland": [
        ("Lukas Hradecky", "Good Goalkeeper", "GK", 83),
        ("Teemu Pukki", "Average", "ST", 77)
    ],
    "Iceland": [
    ],
    "Croatia": [
        ("Dominik Livakovic", "Good Goalkeeper", "GK", 84),
        ("Josko Gvardiol", "Good Defender", "CB", 86),
        ("Luka Modric", "Good Midfielder", "CM", 88),
        ("Ivan Perisic", "Good Midfielder", "W", 83),
        ("Andrej Kramaric", "Average", "ST", 81)
    ],
    "Poland": [
        ("Wojciech Szczesny", "Good Goalkeeper", "GK", 85),
        ("Nicola Zalewski", "Average", "FB", 77),
        ("Piotr Zielinski", "Good Midfielder", "CM", 83),
        ("Robert Lewandowski", "Good Striker", "ST", 90)
    ],
    "Switzerland": [
        ("Manuel Akanji", "Good Defender", "CB", 84),
        ("Granit Xhaka", "Good Midfielder", "CM", 83),
        ("Breel Embolo", "Average", "ST", 80)
    ],
    "Austria": [
        ("David Almer", "Average", "GK", 77),
        ("Stefan Lainer", "Average", "FB", 76),
        ("Marcel Sabitzer", "Good Midfielder", "CM", 82),
        ("Marko Arnautovic", "Average", "ST", 81)
    ],
    "Ukraine": [
        ("Andriy Lunin", "Good Goalkeeper", "GK", 82),
        ("Ilya Zabarnyi", "Average", "CB", 80),
        ("Mykhailo Mudryk", "Average", "W", 81),
        ("Artem Dovbyk", "Good Striker", "ST", 83)
    ],
    "Serbia": [
        ("Sergej Milinkovic-Savic", "Good Midfielder", "CM", 84),
        ("Aleksandar Mitrovic", "Good Striker", "ST", 82)
    ],
    "Czech Republic": [
    ],
    "Hungary": [
    ],
}
