# ===========================================================================
#  Second (and below) domestic tiers for countries that previously only
#  had their top flight in the database.  Adds depth so "every club"
#  coverage matches real league pyramids.
# ===========================================================================

EXTRA_LEAGUES_DIVISIONS = {
    "Belgian Challenger Pro League": {
        "SK Beveren": 60, "Zulte Waregem": 58, "Deinze": 58, "Lommel SK": 57,
        "Patro Eisden Maasmechelen": 55, "KV Oostende": 56, "RAAL La Louvière": 54,
        "RFC Seraing": 54, "Lierse Kempenzonen": 53, "KMSK Deinze": 57,
        "RSCA Futures": 52, "Club NXT": 52, "FC Knokke": 51, "Racing White Daring": 50,
    },
    "Portugal Liga 3": {
        "CD Mafra": 55, "Academico Viseu": 54, "Varzim SC": 52,
        "SC Covilha": 51, "UD Leiria": 56, "SCU Torreense": 53,
        "Alverca": 52, "Caldas SC": 50, "Amora FC": 49, "Oliveirense": 48,
        "Anadia FC": 47, "Sanjoanense": 46, "OElvas": 45, "Leixoes SC B": 44,
        "FC Vianense": 43, "Dumiense FC": 42,
    },
    "French National 3 - Representative": {
        "AS Saint-Priest": 44, "FC Bassin d'Arcachon": 43, "Montferrand": 42,
        "US Colomiers": 41, "Olympique Alès": 40, "Stade Pontivy": 39,
        "US Saint-Malo": 40, "Voltigeurs de Châteaubriant": 38,
        "Etoile FC Fréjus": 39, "FC Martigues B": 36,
    },
    "English National League North - Representative": {
        "Scunthorpe United": 46, "Chester FC": 45, "Kidderminster Harriers": 44,
        "Brackley Town": 43, "King's Lynn Town": 42, "Spennymoor Town": 41,
        "South Shields": 42, "York City": 45, "Darlington": 40,
        "Alfreton Town": 39, "Curzon Ashton": 38, "Boston United": 40,
    },
    "English National League South - Representative": {
        "Torquay United": 47, "Bath City": 44, "Welling United": 40,
        "Dartford": 41, "Hampton & Richmond Borough": 40, "Ebbsfleet United": 42,
        "Slough Town": 39, "Worthing": 41, "Chippenham Town": 38,
        "Farnborough": 39, "Havant & Waterlooville": 40, "Eastbourne Borough": 38,
    },
    "Spanish Tercera Federacion - Representative": {
        "UD Lanzarote": 36, "CD Leganes B": 38, "Rayo Vallecano B": 37,
        "Villarreal C": 38, "Real Betis B": 42, "Cadiz CF B": 40,
        "SD Huesca B": 36, "Real Murcia Imperial": 39, "CD Guijuelo": 37,
        "SD Compostela": 38, "AD Ceuta B": 35, "UP Langreo": 36,
    },
    "German Regionalliga - Representative": {
        "Rot-Weiss Oberhausen": 48, "Wuppertaler SV": 47, "Alemannia Aachen II": 44,
        "Borussia Mönchengladbach II": 46, "FC Köln II": 46, "Fortuna Düsseldorf II": 45,
        "Eintracht Frankfurt II": 48, "SV Elversberg II": 44, "FSV Frankfurt": 46,
        "TSV Havelse": 44, "Hannover 96 II": 46, "Werder Bremen II": 46,
        "Bayern München II": 50, "SpVgg Greuther Fürth II": 44, "1. FC Nürnberg II": 45,
        "TSV Steinbach Haiger": 46, "Kickers Offenbach": 50, "FSC Dynamo Berlin": 44,
    },
    "Turkish TFF 2. Lig - Representative": {
        "Amed SK": 50, "Şanlıurfaspor": 49, "Isparta 32 Spor": 46,
        "24 Erzincanspor": 47, "Menemen FK": 48, "İnegölspor": 46,
        "Belediye Derincespor": 47, "Van Spor FK": 48, "Sarıyer SK": 50,
        "1207 Antalyaspor": 46, "Karacabey Belediyespor": 45, "Zonguldak Kömürspor": 46,
    },
    "Greek Gamma Ethniki - Representative": {
        "Kalamata": 48, "Panachaiki": 48, "AEL Larissa": 52,
        "Aiolikos": 44, "Tilikratis Lefkada": 43, "Kozani FC": 44,
        "Panionios": 49, "Episkopi FC": 43, "Fostiras": 42, "Agios Nikolaos": 43,
    },
    "Polish II Liga": {
        "Chojniczanka Chojnice": 52, "Hutnik Krakow": 51, "Skra Czestochowa": 50,
        "Stal Stalowa Wola": 50, "KKS Kalisz": 49, "Kotwica Kolobrzeg": 49,
        "Olimpia Elblag": 47, "Polonia Bytom": 49, "Radunia Stezyca": 47,
        "Zaglebie Sosnowiec": 52, "Wisla Pulawy": 46, "Sokół Ostróda": 46,
    },
    "Saudi First Division": {
        "Al-Qadsiah": 62, "Al-Ettifaq": 60, "Al-Khaleej": 58, "Al-Ahli Saudi": 58,
        "Al-Taawon Buraidah": 56, "Al-Riyadh": 56, "Al-Tai": 54, "Damac": 54,
        "Al-Jabalain": 52, "Al-Batin": 52, "Al-Arabi Saudi": 50, "Al-Adalah": 50,
        "Al-Najma Saudi": 48, "Jeddah Club": 48, "Al-Kawkab": 47, "Al-Sahel": 46,
    },
    "Japan J2 League": {
        "Shimizu S-Pulse": 64, "Albirex Niigata": 62, "Montedio Yamagata": 58,
        "V-Varen Nagasaki": 60, "Oita Trinita": 56, "JEF United Chiba": 56,
        "Vegalta Sendai": 55, "Tokyo Verdy": 55, "Machida Zelvia": 57,
        "Zweigen Kanazawa": 52, "Roasso Kumamoto": 52, "Fagiano Okayama": 54,
        "Blaublitz Akita": 52, "Renofa Yamaguchi": 51, "Iwaki FC": 53,
        "Tochigi SC": 50, "Jubilo Iwata": 60, "Busan IPark": 58,
        "Omiya Ardija": 54, "Ventforet Kofu": 55,
        "Ehime FC": 49, "Avispa Fukuoka": 62,
    },
    "Japan J3 League": {
        "Gainare Tottori": 50, "FC Ryukyu": 51, "Kagoshima United": 52,
        "YSCC Yokohama": 47, "Fukushima United": 48, "Azul Claro Numazu": 47,
        "Vanraure Hachinohe": 49, "Kamatamare Sanuki": 48, "Matsumoto Yamaga": 56,
        "Iwate Grulla Morioka": 49, "Sagamihara FC": 48, "Tegevajaro Miyazaki": 47,
        "Imabari FC": 49, "Nara Club": 48, "Giravanz Kitakyushu": 51,
        "FC Osaka": 47, "Tochigi City": 46, "Criacao Shinjuku": 45,
    },
    "South Korea K League 2": {
        "Busan IPark": 58, "FC Anyang": 56, "Bucheon FC 1995": 52,
        "Gyeongnam FC": 54, "Seoul E-Land": 54, "Ansan Greeners": 50,
        "Cheonan City": 49, "Chungnam Asan": 52, "Chungbuk Cheongju": 49,
        "Seongnam FC": 56, "Jeonnam Dragons": 55, "Gimcheon Sangmu": 58,
        "Suwon Samsung Bluewings": 58,
    },
    "Mexican Liga Premier Serie A - Representative": {
        "Tampico Madero": 44, "Coras de Nayarit": 42, "UAZ Zacatecas": 40,
        "Sonora FC": 41, "Tecos de la UAG": 45, "Irapuato": 46,
        "Aguacateros de Periban": 39, "Aztecas UFO": 38, "Real Apodaca": 40,
        "Tepatitlan B": 37,
    },
    "Chinese League Two - Representative": {
        "Yunnan Yukun": 48, "Nantong Zhiyun B": 44, "Jilin Light Industry": 42,
        "Hubei Istar": 44, "Guangdong GZ-Power": 45, "Shanghai Jiading": 46,
        "Haikou Mingcheng": 42, "Qingdao Hainiu B": 44, "Luoyang Longmen": 43,
        "Wuhan Jiangcheng": 44, "Xiamen Yuandao": 41, "Sichuan Mintai": 42,
    },
    "UAE First Division League": {
        "Al Urooba": 50, "Dibba Al Fujairah": 49, "Ajman": 48,
        "Hatta Club": 49, "Al Hamriyah": 48, "Masfout Club": 46,
        "Gulf United": 45, "Al Rams": 44, "Fujairah FC": 48,
        "Al Thaid": 45, "Beachboys FC": 43, "Dibba Al Hisn": 46,
    },
    "Thai League 2": {
        "Nakhon Si United": 50, "Kasetsart FC": 48, "Chiang Mai FC": 49,
        "Uthai Thani": 50, "Ayutthaya United": 48, "Chainat Hornbill": 48,
        "Phitsanulok FC": 47, "Krabi FC": 46, "Nakhon Pathom": 50,
        "Pattaya United": 48, "Lampang FC": 48, "Muang Loei": 45,
        "Samut Sakhon": 44, "Sisaket FC": 47,
    },
    "Vietnam V.League 2": {
        "Long An FC": 46, "Can Tho FC": 44, "Phu Dong Ninh Binh": 45,
        "Da Nang Youth": 44, "Sanna Khanh Hoa": 46, "Binh Thuan": 43,
        "Dong Nai FC": 44, "Kien Giang": 42, "Vinh Long": 43, "Hue FC": 44,
    },
    "Indonesian Liga 2 - Representative": {
        "Persiraja Banda Aceh": 46, "Sriwijaya FC": 48, "Persikabo 1973": 46,
        "PSMS Medan": 47, "Persiba Balikpapan": 45, "Deltras Sidoarjo": 43,
        "Persela Lamongan": 46, "Gresik United": 44, "Persewangi Banyuwangi": 42,
        "PSKC Cimahi": 42, "Persikas Subang": 41, "Semeru FC": 40,
        "Persipal Palu": 41, "Perseput United": 40, "Nusantara United": 42,
        "Adhyaksa Farmel": 41,
    },
    "Indian I-League 2": {
        "Dempo SC": 46, "Kolkata United": 42, "Bengaluru United": 44,
        "Kerala FC": 42, "Sudeva FC": 43, "Rajasthan United": 43,
        "Bhawanipore FC": 41, "Ozone FC": 40,
    },
}