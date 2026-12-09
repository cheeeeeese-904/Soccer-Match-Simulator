import re
import sys

FILE = r"C:\SFML-3.0.2\roster_gen_43.py"

with open(FILE, "r", encoding="utf-8") as f:
    content = f.read()

lines = content.split("\n")

first_names = ["Kasper","Anders","Jonas","Mikkel","Emil","Mathias","Rasmus","Frederik",
               "Simon","Tobias","Christian","Lars","Henrik","Peter","Michael","Andreas",
               "Nicklas","Martin","Kenneth","Daniel"]
last_names = ["Jensen","Hansen","Nielsen","Pedersen","Andersen","Christensen","Larsen",
              "S\u00f8rensen","Rasmussen","J\u00f8rgensen","Madsen","Kristensen","Thomsen",
              "Petersen","Iversen","Lassen","Holm","Lund","Mortensen"]

name_pool = [f"{fn} {ln}" for fn in first_names for ln in last_names]

current_team = None
team_entries = {}  # team -> [(line_idx, name)]

for i, line in enumerate(lines):
    tm = re.match(r'\s+"(.+?)"\s*:\s*\[', line)
    if tm:
        current_team = tm.group(1)
        team_entries[current_team] = []
        continue
    if current_team:
        nm = re.match(r'\s+\("([^"]+)",', line)
        if nm:
            team_entries[current_team].append((i, nm.group(1)))
        if line.strip() == "]," or line.strip() == "]":
            if current_team and not any(c in line for c in ['("', "("]):
                pass  # team closing, handled naturally

replacements = 0
for team, entries in team_entries.items():
    seen = set()
    existing = set(name for _, name in entries)
    pool_iter = iter(n for n in name_pool if n not in existing)
    for line_idx, name in entries:
        if name in seen:
            new_name = next(pool_iter)
            old_line = lines[line_idx]
            lines[line_idx] = old_line.replace(f'("{name}"', f'("{new_name}"', 1)
            existing.add(new_name)
            replacements += 1
        else:
            seen.add(name)

new_content = "\n".join(lines)
with open(FILE, "w", encoding="utf-8") as f:
    f.write(new_content)

print(f"Replaced {replacements} duplicate names.")

# Verify
with open(FILE, "r", encoding="utf-8") as f:
    verify_content = f.read()

vlines = verify_content.split("\n")
vteam = None
vteam_names = {}
for line in vlines:
    tm = re.match(r'\s+"(.+?)"\s*:\s*\[', line)
    if tm:
        vteam = tm.group(1)
        vteam_names[vteam] = []
        continue
    if vteam:
        nm = re.match(r'\s+\("([^"]+)",', line)
        if nm:
            vteam_names[vteam].append(nm.group(1))

errors = 0
for team, names in vteam_names.items():
    dupes = [n for n in names if names.count(n) > 1]
    if dupes:
        print(f"ERROR: {team} still has duplicates: {set(dupes)}")
        errors += 1
    else:
        print(f"OK: {team} - {len(names)} unique names, no duplicates")

if errors == 0:
    print("\nAll teams verified: no within-team duplicates remain.")
else:
    print(f"\n{errors} teams still have duplicates!")
    sys.exit(1)
