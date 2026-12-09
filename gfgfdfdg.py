import random
import json
from pathlib import Path

SAVE_FILE = Path('rpg_save.json')

class Player:
    def __init__(self):
        self.name = 'Hero'
        self.hp = 20
        self.max_hp = 20
        self.attack = 5
        self.level = 1
        self.xp = 0
        self.gold = 0
        self.inventory = {'Potion': 1}

    def heal(self, amount):
        self.hp = min(self.max_hp, self.hp + amount)

    def gain_xp(self, amount):
        self.xp += amount
        while self.xp >= self.level * 10:
            self.xp -= self.level * 10
            self.level += 1
            self.max_hp += 5
            self.attack += 2
            self.hp = self.max_hp
            print(f'LEVEL UP! You are now level {self.level}.')

    def alive(self):
        return self.hp > 0

class Enemy:
    def __init__(self, name, hp, attack, xp, gold):
        self.name = name
        self.hp = hp
        self.attack = attack
        self.xp = xp
        self.gold = gold

    def alive(self):
        return self.hp > 0

ENEMIES = [
    ('Slime', 8, 2, 5, 3),
    ('Goblin', 12, 3, 8, 5),
    ('Wolf', 10, 4, 7, 4),
    ('Boss Knight', 25, 6, 20, 15),
]

QUESTS = [
    {'title': 'The Lost Potion', 'target': 'Slime', 'reward_gold': 10, 'reward_xp': 8},
    {'title': 'Goblin Trouble', 'target': 'Goblin', 'reward_gold': 15, 'reward_xp': 12},
]

class Game:
    def __init__(self):
        self.player = Player()
        self.quest_index = 0
        self.boss_defeated = False

    def save(self):
        data = {
            'player': self.player.__dict__,
            'quest_index': self.quest_index,
            'boss_defeated': self.boss_defeated,
        }
        SAVE_FILE.write_text(json.dumps(data, indent=2))
        print('Game saved.')

    def load(self):
        if SAVE_FILE.exists():
            data = json.loads(SAVE_FILE.read_text())
            self.player.__dict__.update(data['player'])
            self.quest_index = data.get('quest_index', 0)
            self.boss_defeated = data.get('boss_defeated', False)
            print('Game loaded.')
        else:
            print('No save file found.')

    def current_quest(self):
        if self.quest_index < len(QUESTS):
            return QUESTS[self.quest_index]
        return None

    def show_stats(self):
        p = self.player
        print('\n=== STATS ===')
        print(f'HP: {p.hp}/{p.max_hp} | ATK: {p.attack} | LVL: {p.level} | XP: {p.xp} | Gold: {p.gold}')
        print('Inventory:', ', '.join(f'{k} x{v}' for k, v in p.inventory.items()) if p.inventory else 'Empty')
        q = self.current_quest()
        if q:
            print(f'Quest: {q["title"]} - Defeat {q["target"]}')
        elif not self.boss_defeated:
            print('Quest: Final Boss unlocked!')
        else:
            print('Quest: Complete!')

    def town(self):
        while self.player.alive():
            self.show_stats()
            print('\n--- TOWN ---')
            print('1) Go to forest')
            print('2) Rest at inn (10 gold)')
            print('3) Use potion')
            print('4) Save')
            print('5) Load')
            print('6) Quit')
            choice = input('> ').strip()
            if choice == '1':
                self.forest()
            elif choice == '2':
                if self.player.gold >= 10:
                    self.player.gold -= 10
                    self.player.heal(10)
                    print('You rested and recovered 10 HP.')
                else:
                    print('Not enough gold.')
            elif choice == '3':
                self.use_potion()
            elif choice == '4':
                self.save()
            elif choice == '5':
                self.load()
            elif choice == '6':
                print('Goodbye.')
                break
            else:
                print('Pick 1-6.')

    def use_potion(self):
        if self.player.inventory.get('Potion', 0) > 0:
            self.player.inventory['Potion'] -= 1
            if self.player.inventory['Potion'] <= 0:
                self.player.inventory.pop('Potion')
            self.player.heal(12)
            print('Potion used.')
        else:
            print('No potion left.')

    def forest(self):
        quest = self.current_quest()
        if quest is None and not self.boss_defeated:
            self.boss_fight()
            return
        name, hp, atk, xp, gold = random.choice(ENEMIES[:3])
        enemy = Enemy(name, hp, atk, xp, gold)
        print(f'\nA wild {enemy.name} appears!')
        self.battle(enemy)
        if quest and not self.boss_defeated and not enemy.alive() and enemy.name == quest['target']:
            self.player.gold += quest['reward_gold']
            self.player.gain_xp(quest['reward_xp'])
            print(f'Quest complete: {quest["title"]}!')
            self.quest_index += 1

    def boss_fight(self):
        enemy = Enemy(*ENEMIES[-1])
        print(f'\nFINAL BOSS: {enemy.name}')
        self.battle(enemy)
        if not enemy.alive():
            self.boss_defeated = True
            self.player.gold += 25
            self.player.gain_xp(30)
            print('You beat the game!')

    def battle(self, enemy):
        while enemy.alive() and self.player.alive():
            print(f'\nYou: {self.player.hp}/{self.player.max_hp} HP | {enemy.name}: {enemy.hp} HP')
            print('1) Attack')
            print('2) Defend')
            print('3) Use potion')
            print('4) Run')
            action = input('> ').strip()
            defended = False
            if action == '1':
                dmg = random.randint(max(1, self.player.attack - 1), self.player.attack + 3)
                enemy.hp -= dmg
                print(f'You hit {enemy.name} for {dmg}.')
            elif action == '2':
                defended = True
                print('You brace for impact.')
            elif action == '3':
                self.use_potion()
            elif action == '4':
                if random.random() < 0.6:
                    print('You escaped!')
                    return
                print('Could not escape!')
            else:
                print('Invalid action.')
                continue
            if enemy.alive():
                edmg = random.randint(1, enemy.attack + 2)
                if defended:
                    edmg = max(1, edmg // 2)
                self.player.hp -= edmg
                print(f'{enemy.name} hits you for {edmg}.')
        if self.player.alive() and not enemy.alive():
            print(f'You defeated {enemy.name}!')
            self.player.gold += enemy.gold
            self.player.gain_xp(enemy.xp)
            if 'Potion' not in self.player.inventory:
                self.player.inventory['Potion'] = 1
                print('You found a Potion.')
        elif not self.player.alive():
            print('You were defeated...')

if __name__ == '__main__':
    print('=== MINI PYTHON RPG ===')
    game = Game()
    while True:
        print('\n1) New Game')
        print('2) Load Game')
        print('3) Quit')
        choice = input('> ').strip()
        if choice == '1':
            game = Game()
            game.town()
        elif choice == '2':
            game.load()
            game.town()
        elif choice == '3':
            break
        else:
            print('Pick 1-3.')
