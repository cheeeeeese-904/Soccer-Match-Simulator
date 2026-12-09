#!/usr/bin/env python3
import random
import os

random.seed(42)

ROSTERS = {}
leagues = {
    "Chinese Super League": {
        "Shanghai Port": 76, "Shandong Taishan": 74, "Beijing Guoan": 73,
        "Guangzhou": 72, "Shanghai Shenhua": 71, "Wuhan Three Towns": 70,
        "Chengdu Rongcheng": 69, "Changchun Yatai": 67, "Tianjin Jinmen Tiger": 66,
        "Shenzhen": 66, "Henan Songshan Longmen": 65, "Zhejiang Professional": 65,
        "Dalian Pro": 64, "Nantong Zhiyun": 63, "Qingdao Hainiu": 62,
        "Meizhou Hakka": 61, "Cangzhou Mighty Lions": 60, "Shanghai Jiading": 59
    },
    "Chinese League One": {
        "Yunnan Yukun": 62, "Guangxi Pingguo": 61, "Nanjing City": 60,
        "Suzhou Dongwu": 59, "Jiangxi Lushan": 58, "Sichuan Jiuniu": 58,
        "Jinan Xingzhou": 57, "Shenyang City": 57, "Heilongjiang Ice City": 56,
        "Dongguan United": 56, "Qingdao Youth Island": 55, "Yanbian Longding": 55,
        "Wuxi Wugo": 54, "Shaanxi Chang'an Athletic": 54, "Dongguan Guanlian": 53,
        "Beijing IT": 53
    },
    "Australian A-League Men": {
        "Melbourne City": 71, "Melbourne Victory": 70, "Sydney FC": 69,
        "Central Coast Mariners": 68, "Western Sydney Wanderers": 67,
        "Adelaide United": 66, "Brisbane Roar": 64, "Wellington Phoenix": 65,
        "Macarthur FC": 63, "Perth Glory": 63, "Newcastle Jets": 62,
        "Western United": 62
    },
    "Qatar Stars League": {
        "Al Sadd": 74, "Al Duhail": 73, "Al Gharafa": 67, "Al Ahli": 69,
        "Al Rayyan": 68, "Al Wakrah": 66, "Al Arabi": 65, "Umm Salal": 64,
        "Al Khor": 62, "Qatar SC": 61, "Al Shamal": 60, "Muaither": 59
    },
    "UAE Pro League": {
        "Al Ain": 74, "Shabab Al Ahli": 73, "Sharjah": 72, "Al Wahda": 71,
        "Al Jazira": 70, "Al Wasl": 69, "Al Nasr": 66, "Baniyas": 67,
        "Ajman": 65, "Khor Fakkan": 64, "Al Bataeh": 62, "Hatta": 61,
        "Dibba": 60, "Ittifaq Kalba": 59
    },
    "Iranian Pro League": {
        "Persepolis": 74, "Esteghlal": 73, "Sepahan": 71, "Tractor": 70,
        "Foolad": 68, "Paykan": 66, "Mes Rafsanjan": 65, "Gol Gohar": 64,
        "Aluminium Hormozgan": 63, "Nassaji": 63, "Havadar": 62,
        "Mes Kerman": 61, "Malavan": 60, "Naft Masjed Soleyman": 59,
        "Sanat Naft": 59, "Shahr Khodro": 58
    },
    "Uzbekistan Super League": {
        "Pakhtakor": 70, "Bunyodkor": 68, "Nasaf": 67, "AGMK": 66,
        "Navbahor": 65, "Lokomotiv Tashkent": 64, "Neftchi Fergana": 63,
        "Sogdiana Jizzakh": 62, "Surkhon": 61, "Olympic Tashkent": 60,
        "Metallurg Bekabad": 60, "Kokand 1912": 59, "Buxoro": 59, "Mash'al": 58
    },
    "Iraq Stars League": {
        "Al Quwa Al Jawiya": 66, "Al Shorta": 65, "Al Zawraa": 64,
        "Al Talaba": 62, "Al Najaf": 61, "Zakho": 60, "Al Minaa": 59,
        "Erbil": 59, "Al Karkh": 58, "Naft Al-Wasat": 58,
        "Amanat Baghdad": 57, "Karbalaa": 56
    },
    "Indian Super League": {
        "Mohun Bagan": 68, "Mumbai City": 67, "Bengaluru FC": 65,
        "Kerala Blasters": 65, "Hyderabad FC": 64, "FC Goa": 64,
        "Chennaiyin FC": 63, "East Bengal": 63, "NorthEast United": 62,
        "Jamshedpur FC": 62, "Odisha FC": 61, "Punjab FC": 60
    },
    "I-League": {
        "Sreenidi Deccan": 58, "Mohammedan": 58, "Gokulam Kerala": 57,
        "Real Kashmir": 56, "Rajasthan United": 55, "Churchill Brothers": 55,
        "Aizawl FC": 54, "Inter Kashi": 54, "NEROCA": 53, "TRAU": 53,
        "Delhi FC": 52, "Kenkre": 52
    },
    "Thai League 1": {
        "Buriram United": 72, "BG Pathum United": 67, "Muangthong United": 68,
        "Chiangrai United": 66, "Port FC": 65, "Chonburi": 64,
        "Ratchaburi": 63,         "Lamphun Warriors": 62, "Khon Kaen United": 61,
        "Nakhon Ratchasima": 60, "Police Tero": 60, "Sukhothai": 59,
        "Trat FC": 59, "Rayong": 58, "Nongbua Pitchaya": 58,
        "Lampang FC": 62
    },
    "V.League 1": {
        "Hanoi FC": 68, "Viettel FC": 66, "Ho Chi Minh City": 65,
        "Hoang Anh Gia Lai": 62, "Hai Phong": 62, "Da Nang": 63,
        "Binh Dinh": 61, "Song Lam Nghe An": 60, "Thanh Hoa": 60,
        "Hong Linh Ha Tinh": 59, "Quang Nam": 58, "Nam Dinh": 58,
        "Quang Ninh Coal": 57, "Long An": 56
    },
    "Malaysia Super League": {
        "Johor Darul Ta'zim": 68, "Selangor": 64, "Kedah Darul Aman": 63,
        "Terengganu": 62, "Sabah": 61, "Sri Pahang": 60, "Perak": 60,
        "Kelantan": 59, "Kuala Lumpur City": 59, "Penang": 58,
        "Melaka United": 57, "Selangor United": 57
    },
    "Indonesia Liga 1": {
        "Persija Jakarta": 66, "Persib Bandung": 65, "Arema FC": 65,
        "Persebaya Surabaya": 64, "PSM Makassar": 64, "Bali United": 63,
        "Borneo Samarinda": 62, "Bhayangkara FC": 60, "Madura United": 61,
        "Persis Solo": 60, "Rans Nusantara": 59, "Dewa United": 59,
        "PSIS Semarang": 58, "PSS Sleman": 58, "Barito Putera": 57,
        "Persik Kediri": 57, "Persita Tangerang": 56, "Persiraja": 55
    }
}

chin_names = [
    ("Li Wei", "LW"), ("Zhang Peng", "CB"), ("Wang Lei", "ST"), ("Chen Jun", "CM"),
    ("Liu Yang", "LB"), ("Yang Tao", "GK"), ("Zhao Hao", "RW"), ("Huang Bin", "CB"),
    ("Zhou Jie", "ST"), ("Xu Ming", "CM"), ("Sun Chao", "RB"), ("Ma Jian", "LW"),
    ("Gao Feng", "CM"), ("Luo Zhi", "CB"), ("Lin Bo", "LB"), ("Tang Yu", "GK"),
    ("Dong Lei", "RW"), ("Han Xiang", "ST"), ("Song Qiang", "CB"), ("Xie Peng", "RB"),
    ("Feng Tao", "CM"), ("Ren Long", "LB"), ("Yu Tao", "ST"), ("Jiang Xin", "GK"),
    ("Pan Wei", "CM"), ("Cai Yang", "RW"), ("Xiao Chen", "LW"), ("Tian Lei", "CB"),
    ("Fan Jing", "ST"), ("Guo Hua", "CM"), ("Xiong Fei", "RB"), ("Sha Jun", "LB"),
    ("Leng Zhi", "CB"), ("Liu Tao", "GK"), ("Bai Yu", "RW"), ("Zou Wen", "CM"),
]
jpn_names = [
    ("Kenji Tanaka", "ST"), ("Yuki Nakamura", "CM"), ("Ryo Suzuki", "CB"),
    ("Takeshi Yamamoto", "GK"), ("Kenta Sato", "LW"), ("Hiroshi Ito", "LB"),
    ("Daisuke Watanabe", "RW"), ("Shota Morimoto", "ST"), ("Junya Sato", "CM"),
    ("Kazuki Oda", "RB"), ("Naoya Kondo", "CB"), ("Masato Kurosu", "GK"),
    ("Toshiya Fujita", "LW"), ("Yoshiro Abe", "ST"), ("Hisato Sato", "CM"),
    ("Shinji Ono", "CM"), ("Koji Nakata", "CB"), ("Yuji Nakazawa", "CB"),
    ("Yoshito Okubo", "ST"), ("Keiji Tamada", "LW"), ("Shunsuke Nakamura", "CM"),
    ("Makoto Hasebe", "CM"), ("Yuto Nagatomo", "LB"), ("Maya Yoshida", "CB"),
]
kor_names = [
    ("Kim Min-jae", "CB"), ("Son Heung-min", "ST"), ("Lee Kang-in", "LW"),
    ("Hwang Hee-chan", "RW"), ("Hwang In-beom", "CM"), ("Cho Gue-sung", "ST"),
    ("Hong Chul", "LB"), ("Jung Woo-young", "CM"), ("Na Sang-ho", "RW"),
    ("Kwon Chang-hoon", "CM"), ("Kim Jin-su", "LB"), ("Kim Young-gwon", "CB"),
    ("Park Ji-soo", "CB"), ("Song Bum-keun", "GK"), ("Jo Hyeon-woo", "GK"),
    ("Lee Yong", "RB"), ("Oh Ban-suk", "CB"), ("Lim Sun-young", "CM"),
    ("Yun Il-lok", "LW"), ("Nam Heung-chul", "ST"), ("Moon Seon-min", "LW"),
    ("Kim Shin-wook", "ST"), ("Lee Chung-yong", "CM"), ("Koo Ja-cheol", "CM"),
]
aus_names = [
    ("Mathew Leckie", "RW"), ("Jamie Maclaren", "ST"), ("Awer Mabil", "LW"),
    ("Aaron Mooy", "CM"), ("Tom Rogic", "CM"), ("Martin Boyle", "RW"),
    ("Craig Goodwin", "LW"), ("Mitch Duke", "ST"), ("Jason Cummings", "ST"),
    ("Andrew Redmayne", "GK"), ("Mat Ryan", "GK"), ("Rhyan Grant", "RB"),
    ("Aziz Behich", "LB"), ("Milos Degenek", "CB"), ("Harry Souttar", "CB"),
    ("Kye Rowles", "CB"), ("Thomas Deng", "CB"), ("James Jeggo", "CM"),
    ("Jackson Irvine", "CM"), ("Riley McGree", "CM"), ("Brandon Borrello", "RW"),
    ("Garang Kuol", "LW"), ("Adam Taggart", "ST"), ("Danny Vukovic", "GK"),
]
me_names = [
    ("Akram Afif", "LW"), ("Ali Alipour", "ST"), ("Mehdi Taremi", "ST"),
    ("Sardar Azmoun", "ST"), ("Omar Abdulrahman", "CM"), ("Rodrigo Tabata", "CM"),
    ("Xavi Hernandez", "CM"), ("Baghdad Bounedjah", "ST"), ("Asamoah Gyan", "ST"),
    ("Almoez Ali", "ST"), ("Youssef Msakni", "LW"), ("Hassan Al-Haydos", "RW"),
    ("Fabio Lima", "CM"), ("Wellington", "ST"), ("Cristian Guanca", "ST"),
    ("Medhi Benatia", "CB"), ("Boualem Khoukhi", "CB"), ("Abdelkarim Hassan", "LB"),
    ("Pedro Miguel", "RB"), ("Ali Mabkhout", "ST"), ("Marcus Berg", "ST"),
    ("Sebastien Soria", "ST"), ("Edmilson Junior", "CM"), ("Assim Madibo", "CM"),
]
ind_names = [
    ("Sunil Chhetri", "ST"), ("Udanta Singh", "RW"), ("Brandon Fernandes", "CM"),
    ("Anirudh Thapa", "CM"), ("Sahal Abdul Samad", "LW"), ("Liston Colaco", "LW"),
    ("Manvir Singh", "ST"), ("Roy Krishna", "ST"), ("Mourtada Fall", "CB"),
    ("Ahmed Jahouh", "CM"), ("Gurpreet Singh Sandhu", "GK"), ("Amrinder Singh", "GK"),
    ("Sandesh Jhingan", "CB"), ("Seriton Fernandes", "RB"), ("Subhasish Bose", "LB"),
    ("Pritam Kotal", "RB"), ("Mandar Rao Desai", "LW"), ("Rowllin Borges", "CM"),
    ("Lenny Rodrigues", "CM"), ("Adil Khan", "CB"), ("Hugo Boumous", "CM"),
    ("Roy Krishna", "ST"), ("Cleiton Silva", "ST"), ("Javi Siverio", "ST"),
]
thai_names = [
    ("Chanathip Songkrasin", "CM"), ("Teerasil Dangda", "ST"), ("Theerathon Bunmathan", "LB"),
    ("Suphanat Mueanta", "ST"), ("Supachok Sarachat", "LW"), ("Kritsada Kaman", "CB"),
    ("Sarach Yooyen", "CM"), ("Thitipan Puangchan", "CM"), ("Adisak Kraisorn", "ST"),
    ("Siwarak Tedsungnoen", "GK"), ("Chatchai Budprom", "GK"), ("Narubodin Weerawatnodom", "RB"),
    ("Pansa Hemviboon", "CB"), ("Tanaboon Kesarat", "CB"), ("Pathompon Charoenrattanapirom", "CM"),
    ("Pokklaw Anan", "CM"), ("Worachit Kanitsribumphen", "RW"), ("Sumanya Purisai", "CM"),
    ("Charyl Chappuis", "CM"), ("Diogo Luis Santo", "ST"), ("Bill", "ST"),
    ("Heberty", "ST"), ("Jakkapan Pornsai", "RW"), ("Nattawut Sombatyotha", "LW"),
]
sea_names = [
    ("Nguyen Quang Hai", "LW"), ("Nguyen Tien Linh", "ST"), ("Do Hung Dung", "CM"),
    ("Que Ngoc Hai", "CB"), ("Bui Tien Dung", "CB"), ("Luong Xuan Truong", "CM"),
    ("Nguyen Cong Phuong", "LW"), ("Phan Van Duc", "RW"), ("Dang Van Lam", "GK"),
    ("Tran Nguyen Manh", "GK"), ("Nguyen Hoang Duc", "CM"), ("Nguyen Tuan Anh", "CM"),
    ("Nguyen Trong Hoang", "RB"), ("Bui Hoang Viet Anh", "CB"), ("Do Duy Manh", "CB"),
    ("Nguyen Phong Hong Duy", "LB"), ("Nguyen Van Toan", "LW"), ("Nguyen Anh Duc", "ST"),
    ("Le Cong Vinh", "ST"), ("Nguyen Van Quyet", "ST"), ("Huynh Nhat Tam", "CM"),
    ("Ngo Dinh Truong", "CM"), ("Nguyen Anh Duc", "ST"), ("Ha Duc Chinh", "ST"),
]
mas_names = [
    ("Safiq Rahim", "CM"), ("Safee Sali", "ST"), ("Norshahrul Idlan", "ST"),
    ("Syafiq Ahmad", "LW"), ("Fadhli Shas", "CB"), ("Khalfan Al-Marmool", "GK"),
    ("Zamani Zamri", "RW"), ("Aidil Zafuan", "CB"), ("Ridzuan Mazlan", "LB"),
    ("Firdaus Faudzi", "RB"), ("Baddrol Bakhtiar", "CM"), ("Amri Yahyah", "ST"),
    ("Khyril Muhymeen", "CM"), ("K. Rajagopal", "GK"), ("Akmal Marjali", "CM"),
    ("Azmil Azali", "CB"), ("Ku Amirrudin", "GK"), ("Syazwan Zainon", "LW"),
    ("Fandi Ahmad", "ST"), ("Irfan Bakti", "CM"), ("Rizal Ghazali", "RB"),
    ("Nasrul Hanafi", "CM"), ("Danial Amier", "CM"), ("Faisal Abdul Halim", "LW"),
]
idn_names = [
    ("Egy Maulana", "LW"), ("Evan Dimas", "CM"), ("Marc Klok", "CM"),
    ("Bambang Pamungkas", "ST"), ("Bambang Tri", "ST"), ("Irfan Bachdim", "RW"),
    ("Stefano Lilipaly", "CM"), ("Saddil Ramdani", "LW"), ("Osvaldo Haay", "LW"),
    ("Ardi Idrus", "LB"), ("Rachmat Irianto", "CB"), ("Koko Ari", "RB"),
    ("Pratama Arhan", "LB"), ("Asnawi Mangkualam", "RB"), ("Marko Simic", "ST"),
    ("Bruno Matos", "CM"), ("Maulana Vikri", "ST"), ("Rizky Ridho", "CB"),
    ("Witan Sulaeman", "LW"), ("Muhammad Ferrari", "CB"), ("Ernando Ari", "GK"),
    ("Aryo Seno", "GK"), ("Adi Satryo", "GK"), ("Nadeo Argawinata", "GK"),
]
generic_south = [
    ("Carlos Silva", "ST"), ("Diego Costa", "ST"), ("Lucas Fernandes", "CM"),
    ("Raphael Santos", "CB"), ("Thiago Almeida", "CM"), ("Paulo Roberto", "LB"),
    ("Robinho", "LW"), ("Marcelo Vieira", "RB"), ("Anderson Lima", "GK"),
    ("Felipe Augusto", "ST"), ("Bruno Henrique", "CM"), ("Paulo Victor", "GK"),
    ("Rafael Ribeiro", "CB"), ("Gabriel Silva", "RW"), ("Matheus Oliveira", "CM"),
    ("Igor Castro", "ST"), ("Leonardo Pereira", "CM"), ("Vinicius Souza", "CB"),
    ("Pedro Henrique", "RB"), ("Gustavo Blanco", "LB"), ("Lucas Paqueta", "CM"),
    ("Everton Ribeiro", "RW"), ("Junior Urso", "CM"), ("Wanderson", "LW"),
]
generic_euro = [
    ("Jan Koller", "ST"), ("Martin Skrtel", "CB"), ("Milan Baros", "ST"),
    ("Tomas Rosicky", "CM"), ("Petr Cech", "GK"), ("Ivan Perisic", "LW"),
    ("Luka Modric", "CM"), ("Ivan Rakitic", "CM"), ("Dejan Lovren", "CB"),
    ("Mateo Kovacic", "CM"), ("Marcelo Brozovic", "CM"), ("Ante Rebic", "RW"),
    ("Andrej Kramaric", "ST"), ("Nikola Vlasic", "CM"), ("Dominik Livakovic", "GK"),
    ("Domagoj Vida", "CB"), ("Joško Gvardiol", "CB"), ("Josip Juranovic", "RB"),
    ("Mario Mandzukic", "ST"), ("Ivan Strinić", "LB"), ("Mateo Susak", "CB"),
    ("Sime Vrsaljko", "RB"), ("Lovro Kalinic", "GK"), ("Marko Pjaca", "LW"),
]

def make_squad(team_name, team_rating, name_pool, league_name):
    squad = []
    used_names = set()
    positions_needed = [
        ("GK", 2), ("CB", 4), ("LB", 2), ("RB", 2), ("CM", 5), ("LW", 2), ("RW", 2), ("ST", 4)
    ]
    
    top_count = max(1, int((team_rating - 50) / 10))
    
    for pos, count in positions_needed:
        for i in range(count):
            if top_count > 0:
                rating = min(90, team_rating + random.randint(-2, 12))
                ptype = "World Class" if rating >= 85 else (
                    "Elite Midfielder" if rating >= 80 else (
                        "Good Striker" if rating >= 75 else "Defender"
                    )
                )
                top_count -= 1
            else:
                rating = max(45, team_rating + random.randint(-16, 2))
                ptype = "Average" if rating < 75 else "Defender"
            
            name_choices = [n for n in name_pool if n[1] == pos and n[0] not in used_names]
            if not name_choices:
                name_choices = [n for n in name_pool if n[0] not in used_names]
            if not name_choices:
                base = random.choice(name_pool)[0].split()[0]
                suffix = random.choice(["Jr", "II", "III", ""])
                pname = f"{base} {suffix}".strip()
                ptype_actual = pos
            else:
                pname, ptype_actual = random.choice(name_choices)
            used_names.add(pname)
            
            final_type = "World Class" if rating >= 85 else (
                "Elite Midfielder" if rating >= 80 else (
                    "Good Striker" if 75 <= rating <= 79 else (
                        "Defender" if 70 <= rating <= 84 else "Average"
                    )
                )
            )
            
            if pos == "GK":
                final_type = "Average" if rating < 75 else final_type
            
            squad.append((pname, final_type, pos, rating))
    
    return squad

for league_name, teams in leagues.items():
    if league_name in ["Chinese Super League", "Chinese League One"]:
        pool = chin_names
    elif league_name == "Australian A-League Men":
        pool = aus_names
    elif league_name in ["Qatar Stars League", "UAE Pro League", "Iranian Pro League", "Iraq Stars League"]:
        pool = me_names
    elif league_name in ["Indian Super League", "I-League"]:
        pool = ind_names
    elif league_name == "Thai League 1":
        pool = thai_names
    elif league_name == "V.League 1":
        pool = sea_names
    elif league_name == "Malaysia Super League":
        pool = mas_names
    elif league_name == "Indonesia Liga 1":
        pool = idn_names
    elif league_name == "Uzbekistan Super League":
        pool = generic_south
    else:
        pool = generic_euro
    
    for team_name, team_rating in teams.items():
        ROSTERS[team_name] = make_squad(team_name, team_rating, pool, league_name)

lines = []
lines.append('ROSTERS = {')
for team_name, squad in ROSTERS.items():
    lines.append(f'    "{team_name}": [')
    for pname, ptype, pos, rating in squad:
        safe_name = pname.replace('"', '\\"')
        lines.append(f'        ("{safe_name}", "{ptype}", "{pos}", {rating}),')
    lines.append('    ],')
lines.append('}')

output_path = r"C:\SFML-3.0.2\roster_asia_1.py"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')

total_teams = sum(len(t) for t in leagues.values())
total_players = sum(len(s) for s in ROSTERS.values())
print(f"Wrote {total_teams} teams, {total_players} players to {output_path}")

for team_name, squad in ROSTERS.items():
    assert len(squad) == 23, f"{team_name} has {len(squad)} players"
    for pname, ptype, pos, rating in squad:
        assert pos in ("GK", "CB", "LB", "RB", "CM", "LW", "RW", "ST"), f"Bad pos {pos} for {pname}"
        assert ptype in ("World Class", "Elite Midfielder", "Good Striker", "Defender", "Average"), f"Bad type {ptype}"
print("All validations passed!")
