import json
import re

# 1. Load the raw JSON data
with open('raw_log_data.json', 'r') as file:
    RAW_LOG_DATA = json.load(file)


def parse_showdown_log(raw_data):
    """
    Extracts complete team configurations (species, item, ability, moves, tera type)
    directly from raw Showdown battle logs.
    """
    teams = []
    log_strings = []

    if isinstance(raw_data, dict):
        for value in raw_data.values():
            if isinstance(value, list):
                log_strings.append(" ".join(str(item) for item in value))
            elif isinstance(value, str):
                log_strings.append(value)
    elif isinstance(raw_data, str):
        log_strings.append(raw_data)

    for log_text in log_strings:
        showteam_lines = re.findall(r'\|showteam\|p[12]\|(.*)', log_text)

        for line in showteam_lines:
            team_members = []
            mon_entries = line.split(']')

            for entry in mon_entries:
                if not entry.strip():
                    continue

                # Unpack Showdown mon structure
                parts = entry.split('|')

                # Retrieve fields
                name = parts[0] if len(parts) > 0 else ""
                species = parts[1] if len(parts) > 1 and parts[1] else name
                item = parts[2] if len(parts) > 2 else ""
                ability = parts[3] if len(parts) > 3 else ""
                moves_str = parts[4] if len(parts) > 4 else ""
                moves = [m.strip() for m in moves_str.split(',') if m.strip()] if moves_str else []
                tera_type = parts[11] if len(parts) > 11 else ""
                species = species.split(',')[0].strip()

                if species:
                    team_members.append({
                        "species": species,
                        "item": item,
                        "ability": ability,
                        "tera_type": tera_type,
                        "moves": moves
                    })

            if team_members and team_members not in teams:
                teams.append(team_members)

    return teams


# 2. PExtract full team details
parsed_teams = parse_showdown_log(RAW_LOG_DATA)

# 3. Create JSON file
with open('vgc_teams_detailed.json', 'w') as f:
    json.dump(parsed_teams, f, indent=2)

print(f"Successfully extracted {len(parsed_teams)} detailed teams to vgc_teams_detailed.json!\n")
print(json.dumps(parsed_teams, indent=2))

