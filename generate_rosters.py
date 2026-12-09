#!/usr/bin/env python3
import random, hashlib

random.seed(42)

NATIONALITIES = {
    'Sweden': ['Eriksson','Larsson','Andersson','Johansson','Karlsson','Nilsson','Olsson','Persson','Svensson','Berg','Hansson','Jonsson','Jansson','Karlberg','Lindqvist','Lundqvist','Mansson','Nystrom','Oberg','Strand','Aberg','Holm','Ek','Blom'],
    'Norway': ['Hansen','Johansen','Olsen','Larsen','Andersen','Pedersen','Berg','Haugen','Eriksen','Solberg','Moen','Dahl','Strand','Vik','Rasmussen','Hagen','Idse','Nordby','Sorensen','Lien','Thorsen','Birkeland','Brekke','Hovland'],
    'Denmark': ['Nielsen','Jensen','Hansen','Andersen','Pedersen','Christensen','Larsen','Sorensen','Rasmussen','Jorgensen','Petersen','Iversen','Mortensen','Kristensen','Olsen','Thomsen','Madsen','Laursen','Krogh','Vestergaard','Dahl','Skov','Hoffman'],
    'Finland': ['Korhonen','Virtanen','Niemi','Heikkinen','Järvinen','Hämäläinen','Laine','Koskinen','Lehtonen','Saarinen','Makinen','Nurmi','Hamalainen','Rantanen','Hietanen','Pulkkinen','Kallio','Laaksonen','Aaltonen','Toivonen','Miettinen','Ketola','Lahti'],
    'Iceland': ['Gudmundsson','Sigurdsson','Helgason','Jonsson','Olafsson','Bjornsson','Gunnarsson','Magnusson','Thorsson','Arnarson','Einarsson','Kristjansson','Stefansson','Finnsson','Gislason','Gretarsson','Hafsteinsson','Palsson','Ragnarsson','Runarsson','Vidarsson','Andresson','Larusson'],
    'Wales': ['Jones','Williams','Davies','Evans','Roberts','Thomas','Lewis','Morgan','Griffiths','Edwards','Hughes','Owen','Price','Rees','Lloyd','Howells','Llewellyn','Richards','Bowen','Morris','Davies','Clarke','Bennett','Harris'],
    'Northern Ireland': ['Thompson','OConnor','Campbell','Wilson','Johnston','Murphy','Kelly','Brown','Duffy','McAllister','Cummings','Harkin','McEleney','Clarke','Doherty','Brennan','Ferry','McLaughlin','Smyth','Armstrong','Coyle','Gallagher','Rafferty','Bradley'],
    'Belarus': ['Goncharenko','Kornilenko','Rodionov','Kovalev','Bressan','Yablonski','Stasevich','Skavysh','Saroka','Volodko','Konyshenkov','Pavlovets','Zhuk','Polyakov','Karev','Tseplyaev','Shumilov','Sokolovski','Nasonov','Kukharkov','Khlebosolov','Vasilyev','Makavchuk','Baga'],
    'Albania': ['Memushaj','Roshi','Balaj','Cikalleshi','Gjimshiti','Ajeti','Hoxha','Basha','Lila','Canaj','Latifi','Gavazaj','Kukaj','Vraniqi','Ndekaj','Torasa','Krymi','Sallahi','Kastrati','Zeneli','Abrashi','Sadiku','Greca','Mavraj'],
    'Bosnia': ['Ibic','Pjanic','Kolasinac','Begovic','Visca','Hadzic','Djuric','Todorovic','Kvrzic','Milicevic','Svraka','Dudic','Stevanovic','Ovcina','Susic','Misimovic','Zvekanovic','Bajic','Grahovac','Jajalo','Zahirovic','Bric','Sivric','Dedic'],
    'Lithuania': ['Novikovas','Cernych','Volkovski','Slivka','Baravykas','Kuklys','Vaitkunas','Klimavicius','Saulius','Spalvis','Maciulski','Panka','Rimkus','Vencevicius','Chvedukas','Vertelis','Sirmauskis','Simkus','Zulpa','Lukosa','Grncarov','Rakels','Freidgeimas','Benedik'],
    'Latvia': ['Ciganiks','Ikaunieks','Uldriķis','Jagodinskis','Savaļnieks','Visnakovs','Gubins','Tarasovs','Rugile','Zjuzins','Karašausks','Kurakins','Reingolds','Klava','Gordijevs','Vardanian','Bulvitis','Maksimenko','Antonovs','Ermakovs','Kolosko','Prohorenkovs','Kamešs','Rugins'],
    'Estonia': ['Vassiljev','Zenjov','Anier','Tamm','Lepik','Puri','Metsepp','Prosa','Kallaste','Haljak','Alozerov','Aigro','Lindpere','Lepistu','Lukka','Kams','Mitt','Teniste','Baranov','Kleiman','Krevet','Kasela','Rattaj','Saliste'],
    'Cyprus': ['Efrem','Sotiriou','Savva','Pita','Avraam','Mavrou','Laifis','Artymatas','Soteriou','Adams','Zelaya','Achilleas','Charalambous','Elias','Giorgallides','Kastanos','Kyriakou','Louka','Makris','Panagiotou','Christou','Wotherspoon','Kirk','Kyprianou'],
    'Moldova': ['Armas','Ivanicenko','Covali','Rosca','Begun','Andronic','Bugaev','Cebotari','Popovici','Suvorov','Zislis','Gheorghiev','Boghiu','Macovei','Goncearenco','Lupan','Dedov','Rasca','Lukjanovs','Rogac','Jardan','Burlacu','Carp','Molla'],
}

POSITION_NAMES = {
    'Sweden': [('GK','mav'), ('CB','son'), ('CB','berg'), ('LB','sson'), ('RB','gren'), ('CM','lund'), ('CM','man'), ('CM','str'), ('LW','kvist'), ('RW','blad'), ('ST','sson'), ('ST','berg'), ('GK','berg'), ('CB','nas'), ('LB','dal'), ('RB','skog'), ('CM','hed'), ('LW','vik'), ('RW','ham'), ('ST','nas'), ('CM','lin'), ('CB','fors'), ('ST','hed')],
    'Norway': [('GK','dahl'), ('CB','sund'), ('CB','myhr'), ('LB','bakke'), ('RB','moen'), ('CM','berg'), ('CM','dal'), ('CM','strand'), ('LW','vold'), ('RW','fjord'), ('ST','slettnes'), ('ST','strand'), ('GK','torp'), ('CB','eng'), ('LB','haug'), ('RB','foss'), ('CM','voll'), ('LW','ryg'), ('RW','nes'), ('ST','moen'), ('CM','land'), ('CB','engen'), ('ST','myre')],
    'Denmark': [('GK','lind'), ('CB','borg'), ('CB','skov'), ('LB','gaard'), ('RB','lund'), ('CM','borg'), ('CM','sten'), ('CM','krag'), ('LW','holm'), ('RW','nord'), ('ST','borg'), ('ST','krogh'), ('GK','myhr'), ('CB','bund'), ('LB','norgaard'), ('RB','svane'), ('CM','toft'), ('LW','vinge'), ('RW','rask'), ('ST','trent'), ('CM','kirk'), ('CB','palm'), ('ST','birk')],
    'Finland': [('GK','salo'), ('CB','lahti'), ('CB','harju'), ('LB','koski'), ('RB','joki'), ('CM','lehti'), ('CM','suvi'), ('CM','joki'), ('LW','tali'), ('RW','vuori'), ('ST','keto'), ('ST','leppa'), ('GK','nurmi'), ('CB','maki'), ('LB','saha'), ('RB','hovi'), ('CM','oja'), ('LW','suo'), ('RW','raha'), ('ST','ahti'), ('CM','luhta'), ('CB','riekki'), ('ST','tahko')],
    'Iceland': [('GK','helgi'), ('CB','thor'), ('CB','arnar'), ('LB','hossi'), ('RB','pall'), ('CM','joi'), ('CM','stef'), ('CM','arri'), ('LW','hadd'), ('RW','olli'), ('ST','gudn'), ('ST','palm'), ('GK','fann'), ('CB','einar'), ('LB','helgi2'), ('RB','hoss2'), ('CM','thor2'), ('LW','arnar2'), ('RW','pall2'), ('ST','joi2'), ('CM','stef2'), ('CB','arri2'), ('ST','gudn2')],
    'Wales': [('GK','davies'), ('CB','jones'), ('CB','williams'), ('LB','evans'), ('RB','thomas'), ('CM','lewis'), ('CM','morgan'), ('CM','roberts'), ('LW','griffiths'), ('RW','edwards'), ('ST','owen'), ('ST','price'), ('GK','rees'), ('CB','lloyd'), ('LB','howells'), ('RB','llewellyn'), ('CM','richards'), ('LW','bowen'), ('RW','morris'), ('ST','clarke'), ('CM','bennett'), ('CB','harris'), ('ST','parry')],
    'Northern Ireland': [('GK','brown'), ('CB','thompson'), ('CB','wilson'), ('LB','campbell'), ('RB','johnston'), ('CM','murphy'), ('CM','kelly'), ('CM','mcall'), ('LW','duffy'), ('RW','cummins'), ('ST','harkin'), ('ST','donnell'), ('GK','oconnor'), ('CB','bradley'), ('LB','riley'), ('RB','ferg'), ('CM','coyle'), ('LW','gallag'), ('RW','rafferty'), ('ST','armstrong'), ('CM','mcginn'), ('CB','mceleen'), ('ST','brennan')],
    'Belarus': [('GK','voevoda'), ('CB','kravets'), ('CB','malashko'), ('LB','kukharchuk'), ('RB','matveenko'), ('CM','nadein'), ('CM','kornienko'), ('CM','osipenko'), ('LW','kobets'), ('RW','platon'), ('ST','kireenko'), ('ST','savostyanov'), ('GK','matvechuk'), ('CB','shkabara'), ('LB','kondrashov'), ('RB','sidorenko'), ('CM','hleb'), ('LW','khachaturyan'), ('RW','marchenko'), ('ST','kavalyonak'), ('CM','sas'), ('CB','sapega'), ('ST','bely')],
    'Albania': [('GK','berisha'), ('CB','hoxha'), ('CB','ajeti'), ('LB','hasani'), ('RB','mavraj'), ('CM','basha'), ('CM','lila'), ('CM','canaj'), ('LW','latifi'), ('RW','gavazaj'), ('ST','balaj'), ('ST','cikalleshi'), ('GK','shehi'), ('CB','gjimshiti'), ('LB','abranashi'), ('RB','ramadani'), ('CM','kukaj'), ('LW','vraniqi'), ('RW','ndekaj'), ('ST','torasa'), ('CM','krymi'), ('CB','sallahi'), ('ST','kastrati')],
    'Bosnia': [('GK','begovic'), ('CB','kolasinac'), ('CB','colovic'), ('LB','susic'), ('RB','lolic'), ('CM','pjanic'), ('CM','hadzic'), ('CM','visca'), ('LW','djuric'), ('RW','todorovic'), ('ST','ibic'), ('ST','ivancic'), ('GK','sehic'), ('CB','pvrcic'), ('LB','bajramovic'), ('RB','kokotovic'), ('CM','sivic'), ('LW','kvrzic'), ('RW','milicevic'), ('ST','svraka'), ('CM','stevanovic'), ('CB','ovcina'), ('ST','zvekanovic')],
    'Lithuania': [('GK','arlauskis'), ('CB','slivka'), ('CB','cherdyncev'), ('LB','baravykas'), ('RB','kuklys'), ('CM','vaitkunas'), ('CM','klimavicius'), ('CM','spalvis'), ('LW','novikovas'), ('RW','cernych'), ('ST','maciulski'), ('ST','rimkus'), ('GK','vietk'), ('CB','belov'), ('LB','lukosa'), ('RB','grncarov'), ('CM','sirmauskis'), ('LW','simkus'), ('RW','zulpa'), ('ST','chvedukas'), ('CM','vertelis'), ('CB','paulauskas'), ('ST','kazlauskas')],
    'Latvia': [('GK','zudovs'), ('CB','jagodinskis'), ('CB','savarniks'), ('LB','visnakovs'), ('RB','tarasovs'), ('CM','ik'), ('CM','ulgri'), ('CM','klava'), ('LW','kara'), ('RW','gor'), ('ST','bulvitis'), ('ST','max'), ('GK','van'), ('CB','anton'), ('LB','kolom'), ('RB','ermak'), ('CM','rugin'), ('LW','kamel'), ('RW','proh'), ('ST','kur'), ('CM','rein'), ('CB','kam'), ('ST','zjuz')],
    'Estonia': [('GK','minder'), ('CB','tamm'), ('CB','metsepp'), ('LB','lepi'), ('RB','puri'), ('CM','vass'), ('CM','zen'), ('CM','aigro'), ('LW','halj'), ('RW','lindpere'), ('ST','anier'), ('ST','prosa'), ('GK','aiko'), ('CB','kams'), ('LB','teniste'), ('RB','mitt'), ('CM','lepi2'), ('LW','kalla'), ('RW','kal'), ('ST','baran'), ('CM','klev'), ('CB','krevet'), ('ST','kasela')],
    'Cyprus': [('GK','georgiou'), ('CB','efrem'), ('CB','sotiriou'), ('LB','savva'), ('RB','pita'), ('CM','avraam'), ('CM','mavrou'), ('CM','laifis'), ('LW','adams'), ('RW','artymatas'), ('ST','soteriou'), ('ST','zelaya'), ('GK','chris'), ('CB','elias'), ('LB','giorg'), ('RB','kastan'), ('CM','kyri'), ('LW','louka'), ('RW','makris'), ('ST','pana'), ('CM','wothers'), ('CB','kirk'), ('ST','kypri')],
    'Moldova': [('GK','melnic'), ('CB','armas'), ('CB','ivanic'), ('LB','covali'), ('RB','rosca'), ('CM','begun'), ('CM','andronic'), ('CM','bugaev'), ('LW','ceb'), ('RW','pop'), ('ST','suvorov'), ('ST','zislis'), ('GK','puhar'), ('CB','gheor'), ('LB','bogh'), ('RB','maco'), ('CM','gonce'), ('LW','lupa'), ('RW','dedov'), ('ST','rasca'), ('CM','lukj'), ('CB','jardan'), ('ST','burlacu')],
}

FIRST_NAMES = {
    'Sweden': ['Erik','Oscar','Anders','Johan','Martin','Magnus','Alexander','Emil','Christian','Pontus','Anton','Jakob','Filip','Gustav','William','Henrik','Carl','Per','Niklas','Sebastian','Lars','Andreas','Fredrik','Mattias','Daniel','Robin','Jonathan','Simon','David','Linus','Albin','Olle','Rasmus','Kalle','Hugo','Nils','Theo','Viggo','Malte','Ludvig','Noah','Viktor','Adam','Liam','Mans','Ivan','Nils','Otto','Felix','Leo'],
    'Norway': ['Martin','Erik','Ole','Thomas','Kristoffer','Mats','Sander','Jonas','Henrik','Daniel','Andreas','Fredrik','Magnus','Sindre','Jakob','Hakon','Vetle','Emil','Vegard','Aron','Max','Oliver','Mathias','Simen','Tobias','Nikolai','Rasmus','Kasper','Ida','Noah','Aksel','Filip','Even','Marcus','Kristian','Jonas','Sondre','Herman','Johannes','Oscar'],
    'Denmark': ['Mikkel','Andreas','Rasmus','Emil','Jesper','Frederik','Nikolaj','Sebastian','Victor','Lukas','Alexander','Christian','Oliver','Magnus','Jonas','Peter','Anders','Simon','Thomas','Lasse','Kasper','William','Adam','Elias','Noah','Oscar','Henrik','Martin','Daniel','Phillip','Lars','Niklas','Mattias','Jacob','Mathias','Albert','Malthe','Soren','Mads','Tobias'],
    'Finland': ['Joona','Eero','Joni','Lassi','Teemu','Mikko','Ville','Jussi','Antti','Juho','Aleksi','Lauri','Samuli','Jimi','Topi','Arttu','Ilkka','Markus','Sami','Harri','Kimmo','Pertti','Pekka','Kalle','Aaro','Henri','Sebastian','Jari','Toni','Olli','Roope','Jere','Atte','Santeri','Miiko','Veeti','Niilo','Toivo','Leo','Daniel'],
    'Iceland': ['Gudmundur','Ari','Hakon','Arnar','Olafur','Jon','Birkir','Albert','Kristinn','Kari','Mikael','Sveinn','Andri','Baldur','Hordur','Finnur','Ragnar','Stefan','Haukur','Runar','Emil','Daniel','Valur','Gretar','Hallgrimur','Leifur','Palmi','Samuel','Asgeir','Kristjan','Oskar','Hafthor','Thorir','Vidar','Sigurdur','Einar','Gisli','Helgi','Snorri','Larus'],
    'Wales': ['Aaron','Ben','Chris','Dan','Dean','Elliot','Harry','Jack','Jamie','Joel','Kieffer','Lee','Lewis','Luke','Mark','Matt','Nathan','Neil','Paul','Rhys','Rob','Ryan','Sam','Scott','Simon','Steffan','Tom','Welsh','Will','Callum','Cameron','Cieron','Connall','Dafydd','Darren','Freddie','Gareth','George','Iwan','Jake'],
    'Northern Ireland': ['Adam','Ben','Callum','Carl','Cathal','Chris','Conor','Craig','Danny','David','Declan','Ethan','Gareth','Greg','Hugh','Jack','Jamie','James','Jeff','Jim','Joe','Jonathan','Kieran','Kyle','Leo','Liam','Marc','Mark','Matthew','Michael','Nathan','Niall','Nicky','Patrick','Peter','Philip','Ricky','Ryan','Sam','Sean'],
    'Belarus': ['Alexander','Aliaksandr','Dmitri','Igor','Maksim','Mikhail','Nikolai','Pavel','Raman','Sergei','Vadim','Vasil','Yevgeni','Aleksei','Andrei','Anton','Artsiom','Dzmitry','Ihar','Ivan','Kanstantsin','Mikalai','Ramaz','Siarhei','Uladzimir','Vadzim','Vital','Yauhen','Aliaksei','Artem','Dzianis','Ivan','Kanstantsin','Maxim','Pavel','Siarhei','Vitali','Yuri','Zmitser'],
    'Albania': ['Ardit','Armando','Blerim','Endri','Ermir','Eugent','Florian','Gentian','Hysen','Ilir','Jasir','Jonatan','Kastriot','Keidi','Ledian','Liridon','Lorenco','Marin','Mergim','Nedim','Odise','Olsi','Panagiotis','Qazim','Rey','Rohan','Sokol','Thomas','Tomas','Xhevdet','Ylber','Arben','Armend','Blerti','Bujar','Dejan','Enea','Ferdinand','Gledi','Klaus'],
    'Bosnia': ['Adi','Adnan','Amer','Asmir','Blaz','Danijel','Darko','Dario','Dzenis','Haris','Igor','Jasmin','Kenan','Kresimir','Lorenco','Matej','Miralem','Muhamed','Nermin','Rade','Rijad','Samir','Semir','Srdan','Tin','Tonci','Vedad','Velibor','Zlatan','Zoran','Ante','Avdija','Bahrudin','Damir','Edin','Fahrudin','Gojko','Goran','Irfan','Joel'],
    'Lithuania': ['Algis','Arvydas','Darius','Deividas','Egidijus','Egidius','Evaldas','Giedrius','Gintaras','Justas','Karolis','Linas','Lukas','Marius','Mindaugas','Nerijus','Paulius','Rolandas','Saulius','Tadas','Tomas','Vaidas','Vaidotas','Valdas','Vytatas','Arnas','Dovydas','Emilijus','Gabrielius','Gytis','Ignas','Jokubas','Justinas','Laurynas','Mantvydas','Nojus','Ovidijus','Rokas','Simas','Titas'],
    'Latvia': ['Aivars','Aleksandrs','Artjoms','Deniss','Dmitrijs','Girts','Guntars','Gints','Igors','Ilja','Janis','Jans','Kaspars','Kristers','Kristaps','Lauma','Marcis','Mareks','Martins','Niks','Olegs','Raimonds','Renars','Roberts','Rodolfs','Ruslans','Sergejs','Vladislavs','Vladimirs','Vlads','Artis','Davids','Denis','Edgars','Gatis','Janis','Krišjānis','Māris','Rihards','Valters'],
    'Estonia': ['Aleksandr','Daniil','Henri','Henro','Ilja','Janno','Jevgeni','Joonas','Kevin','Konstantin','Mark','Martti','Markus','Mikk','Nikita','Oleg','Peeter','Ragnar','Rasmus','Ristom','Sander','Siim','Sander','Sergei','Taavi','Tairo','Tamm','Teet','Tom','Tomas','Aivo','Andres','Enar','Indrek','Jüri','Kaarel','Kristjan','Mikk','Priit','Rauno'],
    'Cyprus': ['Andreas','Andreas','Charalambos','Christos','Dimitris','Efstathios','Giorgos','Grigoris','Ioannis','Kyriakos','Loukas','Michalis','Marios','Nikos','Panayiotis','Panicos','Petros','Stavros','Stefanos','Savvas','Thanasis','Thomas','Vasilis','Zacharias','Adam','Adonis','Antonis','Christakis','Demetris','Doros','Elias','Georgios','Haris','Iakovos','Jason','Joseph','Lefteris','Loizos','Marcos','Nectarios'],
    'Moldova': ['Alexandru','Andrei','Artiom','Cristian','Cristofor','Dmitri','Dorin','Dumitru','Eugen','Gheorghe','Gicu','Igor','Ilian','Iurie','Ion','Marian','Mihai','Nicolae','Radu','Ruslan','Sergiu','Sergiu','Stanislav','Sveatoslav','Veaceslav','Victor','Viorel','Vladislav','Alexandru','Andrei','Artiom','Catalin','Constantin','Dinu','Filip','Gabi','Igor','Iulian','Marcel','Stefan'],
}

def _real_name_pool(country):
    """Resolve a country to a pool of real footballer full names."""
    import sys
    try:
        if "C:\\SFML-3.0.2" not in sys.path:
            sys.path.insert(0, "C:\\SFML-3.0.2")
        from football_sim.world.squads import NAME_POOLS, GENERIC_NAMES
    except Exception:
        return None
    pools = {}
    pools["sweden"] = NAME_POOLS["sweden"]
    pools["norway"] = NAME_POOLS["norway"]
    pools["denmark"] = NAME_POOLS["denmark"]
    pools["finland"] = NAME_POOLS["finland"]
    pools["iceland"] = NAME_POOLS["iceland"]
    pools["england"] = NAME_POOLS["england"]
    pools["ireland"] = NAME_POOLS["ireland"]
    pools["greece"] = NAME_POOLS["greece"]
    def _combo(*keys):
        out = []
        for k in keys:
            pool = pools.get(k, NAME_POOLS.get(k))
            if pool:
                out.extend(pool)
        return list(dict.fromkeys(out))

    pools["east_europe_ext"] = _combo("east_europe", "ukraine", "russia", "poland", "czech_republic",
                                      "romania", "bulgaria", "slovakia", "serbia", "croatia",
                                      "hungary", "turkey")
    pools["balkans_ext"] = _combo("balkans", "croatia", "serbia")
    pools["cyprus_ext"] = _combo("greece")
    key = {
        "Sweden": "sweden", "Norway": "norway", "Denmark": "denmark", "Finland": "finland",
        "Iceland": "iceland", "Wales": "england", "Northern Ireland": "ireland",
        "Belarus": "east_europe_ext", "Albania": "balkans_ext", "Bosnia": "balkans_ext",
        "Lithuania": "east_europe_ext", "Latvia": "east_europe_ext", "Estonia": "east_europe_ext",
        "Cyprus": "cyprus_ext", "Moldova": "east_europe_ext",
    }.get(country, "england")
    return pools[key] or GENERIC_NAMES


def gen_name(country, idx):
    rnd = hashlib.md5(f"{country}{idx}".encode()).hexdigest()
    r = int(rnd[:8], 16)
    pool = _real_name_pool(country)
    if pool:
        return pool[r % len(pool)]
    first_pool = FIRST_NAMES.get(country, FIRST_NAMES['Sweden'])
    nat_pool = NATIONALITIES.get(country, NATIONALITIES['Sweden'])
    first = first_pool[r % len(first_pool)]
    last = nat_pool[(r >> 8) % len(nat_pool)]
    return f"{first} {last}"

def gen_type(team_ovr, position):
    # Best player ~ team_ovr + 8-12, worst ~ team_ovr - 15-20
    if team_ovr >= 75:
        tiers = [
            (1, 85, 89, "World Class"),
            (2, 80, 84, "Elite Midfielder"),
            (4, 75, 79, "Good Striker"),
            (6, 70, 74, "Defender"),
            (10, 62, 70, "Average"),
        ]
    elif team_ovr >= 65:
        tiers = [
            (1, 80, 84, "World Class"),
            (2, 76, 80, "Elite Midfielder"),
            (3, 72, 76, "Good Striker"),
            (6, 68, 73, "Defender"),
            (11, 60, 68, "Average"),
        ]
    elif team_ovr >= 55:
        tiers = [
            (1, 72, 76, "Defender"),
            (2, 68, 73, "Good Striker"),
            (4, 65, 70, "Average"),
            (6, 62, 67, "Average"),
            (10, 57, 63, "Average"),
        ]
    elif team_ovr >= 45:
        tiers = [
            (1, 66, 70, "Good Striker"),
            (2, 62, 66, "Average"),
            (4, 58, 63, "Average"),
            (6, 55, 60, "Average"),
            (10, 50, 57, "Average"),
        ]
    else:
        tiers = [
            (1, 60, 64, "Average"),
            (2, 56, 61, "Average"),
            (4, 52, 58, "Average"),
            (6, 48, 54, "Average"),
            (10, 42, 50, "Average"),
        ]
    
    # GK and CB get slight boost
    pos_mult = 1.0
    if position == 'GK':
        pos_mult = 0.97
    elif position in ('CB', 'LB', 'RB'):
        pos_mult = 0.98
    
    cumulative = 0
    for count, lo, hi, typ in tiers:
        cumulative += count
        if idx < cumulative:
            base = lo + (r_val % (hi - lo + 1))
            return typ, max(lo, min(hi, base))
    
    # Default
    return "Average", team_ovr - 5

# Read existing partial file
with open('C:/SFML-3.0.2/roster_missing_eu_5.py', 'r', encoding='utf-8') as f:
    pass

teams_data = [
    # Allsvenskan Sweden (4)
    ('AIK', 68, 'Sweden'), ('GIF Sundsvall', 53, 'Sweden'), ('Helsingborgs IF', 56, 'Sweden'), ('Mjallby AIF', 58, 'Sweden'),
    # Superettan Sweden (10)
    ('FC Sweden', 42, 'Sweden'), ('Falkenbergs FF', 47, 'Sweden'), ('Gais', 48, 'Sweden'), ('IK Brage', 49, 'Sweden'),
    ('Jonkopings Sodra', 50, 'Sweden'), ('Skovde AIK', 45, 'Sweden'), ('Vasalunds IF', 41, 'Sweden'), ('Vasteras SK', 55, 'Sweden'),
    ('Orebro SK', 54, 'Sweden'), ('Osters IF', 53, 'Sweden'),
    # Eliteserien Norway (7)
    ('Brann Bergen', 68, 'Norway'), ('FK Bodo/Glimt', 76, 'Norway'), ('Odd', 59, 'Norway'),
    ('Sandefjord', 56, 'Norway'), ('Stabaek', 57, 'Norway'), ('Stromsgodset', 64, 'Norway'), ('Tromso IL', 62, 'Norway'),
    # OBOS-ligaen Norway (9)
    ('Alta IF', 39, 'Norway'), ('Eidsvold Turn', 42, 'Norway'), ('Hodd', 45, 'Norway'), ('Mjondalen', 49, 'Norway'),
    ('Moss FK', 46, 'Norway'), ('Skjetten', 40, 'Norway'), ('Sogndal', 51, 'Norway'), ('Start Kristiansand', 53, 'Norway'),
    ('Asane', 46, 'Norway'),
    # Danish Superliga (4)
    ('FC Kobenhavn', 75, 'Denmark'), ('FC Nordsjaelland', 69, 'Denmark'), ('Lyngby BK', 56, 'Denmark'), ('Sonderjyske', 55, 'Denmark'),
    # Danish 1st Division (4)
    ('AB Gladsaxe', 47, 'Denmark'), ('B 93', 46, 'Denmark'), ('Fremad Amager', 49, 'Denmark'), ('Middelfart', 41, 'Denmark'),
    # Veikkausliiga Finland (4)
    ('FC Honka', 56, 'Finland'), ('FC Ilves', 57, 'Finland'), ('Lahti', 52, 'Finland'), ('TPS Turku', 53, 'Finland'),
    # Ykkosliiga Finland (7)
    ('Atlantis', 38, 'Finland'), ('FF Jaro', 45, 'Finland'), ('KTP Kotka', 47, 'Finland'), ('Oriol JJK', 37, 'Finland'),
    ('PEPO Lappeenranta', 42, 'Finland'), ('PK-35 Vantaa', 39, 'Finland'), ('SalPa', 41, 'Finland'),
    # Icelandic Besta deild (2)
    ('Fram Reykjavik', 46, 'Iceland'), ('Leiknir Reykjavik', 44, 'Iceland'),
    # Cymru Premier Wales (5)
    ('Cardiff Met University', 48, 'Wales'), ('Connahs Quay Nomads', 56, 'Wales'), ('Flint Town United', 45, 'Wales'),
    ('Pontypridd United', 44, 'Wales'), ('The New Saints', 60, 'Wales'),
    # NIFL Premiership Northern Ireland (2)
    ('Dungannon Swifts', 46, 'Northern Ireland'), ('Larne', 52, 'Northern Ireland'),
    # Belarusian Higher League (9)
    ('Belshina Bobruisk', 47, 'Belarus'), ('Dnepr Mogilev', 50, 'Belarus'), ('FC Gomel', 53, 'Belarus'),
    ('FC Minsk', 50, 'Belarus'), ('FC Slavia Mozyr', 48, 'Belarus'), ('Lokomotiv Gomel', 44, 'Belarus'),
    ('Naftan Novopolotsk', 49, 'Belarus'), ('Sputnik Rechitsa', 42, 'Belarus'), ('Torpedo-BelAZ Zhodino', 54, 'Belarus'),
    # Albanian Superiore (4)
    ('Egnatia', 47, 'Albania'), ('KF Tirana', 58, 'Albania'), ('Kukesi', 55, 'Albania'), ('Vllaznia Shkoder', 54, 'Albania'),
    # Bosnian Premier League (3)
    ('FK Sloboda Tuzla', 49, 'Bosnia'), ('FK Zeljeznicar Sarajevo', 57, 'Bosnia'), ('NK Olimpik Sarajevo', 46, 'Bosnia'),
    # Lithuanian A Lyga (4)
    ('Dziugas Telsiai', 47, 'Lithuania'), ('FA Siauliai', 50, 'Lithuania'), ('Neptunas Klaipeda', 46, 'Lithuania'),
    ('Suduva Marijampole', 56, 'Lithuania'),
    # Latvian Virsliga (4)
    ('BFC Daugavpils', 48, 'Latvia'), ('FK RFS', 53, 'Latvia'), ('Liepaja', 54, 'Latvia'), ('Valmiera FC', 55, 'Latvia'),
    # Estonian Premium Liiga (3)
    ('FC Elva', 40, 'Estonia'), ('JK Tulevik Viljandi', 43, 'Estonia'), ('Tallinna Kalev', 47, 'Estonia'),
    # Cypriot First Division (7)
    ('AEL Limassol', 58, 'Cyprus'), ('APOEL Nicosia', 68, 'Cyprus'), ('Akritas Chlorakas', 44, 'Cyprus'),
    ('Anorthosis Famagusta', 63, 'Cyprus'), ('Enosis Neon Paralimniou', 49, 'Cyprus'), ('Omonia Nicosia', 66, 'Cyprus'),
    ('PAOK Cyprus', 52, 'Cyprus'),
    # Cypriot Second Division (14)
    ('AEZ Zakakiou', 39, 'Cyprus'), ('AS Omonia Lakatamias', 37, 'Cyprus'), ('ASIL Lysi', 43, 'Cyprus'),
    ('Anagennisi Deryneia', 41, 'Cyprus'), ('Atromitos Yeroskipou', 37, 'Cyprus'), ('Digenis Morphou', 45, 'Cyprus'),
    ('ENAD Polis Chrysochous', 34, 'Cyprus'), ('FC Episkopi', 40, 'Cyprus'), ('Iraklis Gerolakkou', 35, 'Cyprus'),
    ('MEAP Nisou', 38, 'Cyprus'), ('Omonia Aradippou', 42, 'Cyprus'), ('Ormideia FC', 38, 'Cyprus'),
    ('PO Xylotymbou', 40, 'Cyprus'), ('Peyia 2014', 36, 'Cyprus'),
    # Moldovan Liga 1 (9)
    ('Codru Lozova', 37, 'Moldova'), ('Granicerul', 35, 'Moldova'), ('Ialoveni', 33, 'Moldova'),
    ('Olimpia Comrat', 36, 'Moldova'), ('Prut Leova', 34, 'Moldova'), ('Real Succes', 39, 'Moldova'),
    ('Speranta', 38, 'Moldova'), ('Sucleia', 40, 'Moldova'), ('Ungheni', 36, 'Moldova'),
    # Moldovan Super Liga (2)
    ('Floresti', 45, 'Moldova'), ('Petrocub-1', 46, 'Moldova'),
    # Extra Finland (1) - makes 118 total
    ('IFK Mariehamn', 52, 'Finland'),
]

POSITIONS_ORDER = ['GK','CB','CB','LB','RB','CM','CM','CM','LW','RW','ST','ST','GK','CB','LB','RB','CM','LW','RW','ST','CM','CB','ST']

output_lines = []
output_lines.append('ROSTERS = {')

for t_idx, (team_name, ovr, country) in enumerate(teams_data):
    output_lines.append(f'    "{team_name}": [')
    
    for p_idx, pos in enumerate(POSITIONS_ORDER):
        rnd = hashlib.md5(f"{team_name}{p_idx}{t_idx}".encode()).hexdigest()
        r_val = int(rnd[:8], 16)
        idx = p_idx
        
        name = gen_name(country, t_idx * 100 + p_idx)
        
        # Generate rating based on team ovr and position
        if ovr >= 75:
            # Stronger team
            rating_ranges = [
                (0, 85, 89), (1, 81, 85), (2, 78, 82), (3, 76, 80), (4, 74, 78),
                (5, 72, 76), (6, 70, 75), (7, 69, 73), (8, 67, 72), (9, 66, 71),
                (10, 65, 70), (11, 64, 69), (12, 63, 68), (13, 62, 67), (14, 61, 66),
                (15, 60, 65), (16, 59, 64), (17, 58, 63), (18, 57, 62), (19, 56, 61),
                (20, 55, 60), (21, 54, 59), (22, 53, 58),
            ]
        elif ovr >= 65:
            rating_ranges = [
                (0, 79, 83), (1, 76, 80), (2, 73, 77), (3, 71, 75), (4, 69, 73),
                (5, 67, 71), (6, 65, 69), (7, 64, 68), (8, 63, 67), (9, 62, 66),
                (10, 61, 65), (11, 60, 64), (12, 59, 63), (13, 58, 62), (14, 57, 61),
                (15, 56, 60), (16, 55, 59), (17, 54, 58), (18, 53, 57), (19, 52, 56),
                (20, 51, 55), (21, 50, 54), (22, 49, 53),
            ]
        elif ovr >= 55:
            rating_ranges = [
                (0, 71, 75), (1, 68, 72), (2, 66, 70), (3, 64, 68), (4, 62, 66),
                (5, 60, 64), (6, 59, 63), (7, 58, 62), (8, 57, 61), (9, 56, 60),
                (10, 55, 59), (11, 54, 58), (12, 53, 57), (13, 52, 56), (14, 51, 55),
                (15, 50, 54), (16, 49, 53), (17, 48, 52), (18, 47, 51), (19, 46, 50),
                (20, 45, 49), (21, 44, 48), (22, 43, 47),
            ]
        elif ovr >= 45:
            rating_ranges = [
                (0, 64, 68), (1, 61, 65), (2, 59, 63), (3, 57, 61), (4, 55, 59),
                (5, 54, 58), (6, 53, 57), (7, 52, 56), (8, 51, 55), (9, 50, 54),
                (10, 49, 53), (11, 48, 52), (12, 47, 51), (13, 46, 50), (14, 45, 49),
                (15, 44, 48), (16, 43, 47), (17, 42, 46), (18, 41, 45), (19, 40, 44),
                (20, 39, 43), (21, 38, 42), (22, 37, 41),
            ]
        else:
            rating_ranges = [
                (0, 57, 61), (1, 54, 58), (2, 52, 56), (3, 50, 54), (4, 49, 53),
                (5, 48, 52), (6, 47, 51), (7, 46, 50), (8, 45, 49), (9, 44, 48),
                (10, 43, 47), (11, 42, 46), (12, 41, 45), (13, 40, 44), (14, 39, 43),
                (15, 38, 42), (16, 37, 41), (17, 36, 40), (18, 35, 39), (19, 34, 38),
                (20, 33, 37), (21, 32, 36), (22, 31, 35),
            ]
        
        # Get rating range
        lo, hi = 40, 50
        for rr_idx, rr_lo, rr_hi in rating_ranges:
            if rr_idx == p_idx:
                lo, hi = rr_lo, rr_hi
                break
        
        rating = lo + (r_val % (hi - lo + 1))
        
        # Determine type based on rating
        if rating >= 85:
            ptype = "World Class"
        elif rating >= 80:
            ptype = "Elite Midfielder"
        elif rating >= 75:
            ptype = "Good Striker"
        elif rating >= 70:
            ptype = "Defender"
        else:
            ptype = "Average"
        
        # Override: defenders always get "Defender" type if rating is in range
        if pos in ('CB', 'LB', 'RB') and 70 <= rating < 85:
            ptype = "Defender"
        
        comma = ',' if p_idx < 22 else ''
        output_lines.append(f'        ("{name}", "{ptype}", "{pos}", {rating}){comma}')
    
    comma = ',' if t_idx < len(teams_data) - 1 else ''
    output_lines.append(f'    ]{comma}')

output_lines.append('}')

with open('C:/SFML-3.0.2/roster_missing_eu_5.py', 'w', encoding='utf-8') as f:
    f.write('\n'.join(output_lines))

print(f"Written {len(teams_data)} teams with {len(teams_data) * 23} total players")
