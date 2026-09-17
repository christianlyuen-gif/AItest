import requests
def get_pokemon_data(name_or_id):
    url = f"https://pokeapi.co/api/v2/pokemon/{str(name_or_id).lower()}"
    response = requests.get(url)

    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error: {response.status_code}")
        return None


data = get_pokemon_data("charizard")

if data:
    print(f"Name: {data['name'].capitalize()}")
    print(f"Height: {data['height'] / 10} m")
    print(f"Weight: {data['weight'] / 10} kg")

    types = [t['type']['name'] for t in data['types']]
    print(f"Types: {', '.join(types)}")

    abilities = [a['ability']['name'] for a in data['abilities']]
    print(f"Abilities: {', '.join(abilities)}")