class Player:
    def __init__(self, name, rating, player_type, position):
        self.name = name
        self.rating = rating
        self.type = player_type  # "World Class", "Good Striker", "Elite Midfielder", "Average", "Defender"
        self.position = position

class Team:
    def __init__(self, name, players, mental_state=3):
        self.name = name
        self.players = players
        self.mental_state = mental_state  # 1-6 (1=nervous, 6=flying)
        self.goals = 0
        self.shots = 0
        self.shots_on_target = 0
        
    def get_player(self, name):
        for player in self.players:
            if player.name == name:
                return player
        return None
