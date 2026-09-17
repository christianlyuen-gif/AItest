import json
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))


class VGCRecommender(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(VGCRecommender, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        return self.net(x)


def normalize_species_name(name, species2idx):
    clean_input = name.strip().lower().replace(" ", "").replace("-", "")
    for real_name in species2idx.keys():
        if real_name.lower().replace(" ", "").replace("-", "") == clean_input:
            return real_name
    return None


def clean_string(val):
    if not val or val == "None":
        return "None"
    return str(val).replace(',', '').strip()


def get_most_frequent(counter_dict, default="None"):
    if not counter_dict:
        return default
    best = max(counter_dict, key=counter_dict.get)
    return clean_string(best)


def get_top_n(counter_dict, n=4):
    if not counter_dict:
        return []
    sorted_items = sorted(counter_dict.items(), key=lambda x: x[1], reverse=True)
    return [clean_string(item[0]) for item in sorted_items[:n]]


def generate_team_recommendations(user_inputs, checkpoint_path='vgc_recommender.pt', top_k=5):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    species2idx = checkpoint['species2idx']
    idx2species = checkpoint['idx2species']
    num_species = checkpoint['num_species']
    knowledge_base = checkpoint['knowledge_base']
    weather_setters = checkpoint.get('weather_setters', {})
    weather_abusers = checkpoint.get('weather_abusers', {})
    pokemon_types = checkpoint.get('pokemon_types', {})  # Map: {"Charizard": ["Fire", "Flying"], ...}

    val_loss = checkpoint.get('val_loss', 0.0)
    val_acc = checkpoint.get('val_acc', 0.0)
    print(f"Loaded model — val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}")

    model = VGCRecommender(input_dim=num_species, hidden_dim=128, output_dim=num_species).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    resolved_starters = []
    for input_name in user_inputs:
        matched_name = normalize_species_name(input_name, species2idx)
        if matched_name:
            resolved_starters.append(matched_name)
        else:
            print(f"Warning: '{input_name}' was not found in the dataset vocabulary.")

    if not resolved_starters:
        return {"error": "No valid Pokémon provided."}

    user_pokemon_output = []
    input_vector = torch.zeros(num_species, dtype=torch.float32)

    active_weathers = set()
    abuser_weathers = set()
    user_primary_types = set()

    for species in resolved_starters:
        idx = species2idx[species]
        input_vector[idx] = 1.0
        build = knowledge_base.get(species, {})

        # Track types present in starting choices
        types = pokemon_types.get(species, [])
        for t in types:
            user_primary_types.add(t)

        for weather, setters in weather_setters.items():
            if species in setters:
                active_weathers.add(weather)
        for weather, abusers in weather_abusers.items():
            if species in abusers:
                abuser_weathers.add(weather)

        user_pokemon_output.append({
            "species": species,
            "item": get_most_frequent(build.get("items", {})),
            "ability": get_most_frequent(build.get("abilities", {})),
            "tera_type": get_most_frequent(build.get("tera_types", {})),
            "moves": get_top_n(build.get("moves", {}), 4),
            "role": "User Selection"
        })

    with torch.no_grad():
        input_tensor = input_vector.unsqueeze(0).to(device)
        logits = model(input_tensor).squeeze(0)

        # Mask user selections
        for species in resolved_starters:
            logits[species2idx[species]] = -float('inf')

        # Target weather dynamics
        target_weathers = active_weathers.union(abuser_weathers)

        if target_weathers:
            # 1. Penalize opposing weather setters & abusers
            for w, setters in weather_setters.items():
                if w not in target_weathers:
                    for s in setters:
                        if s in species2idx:
                            logits[species2idx[s]] -= 5.0
            for w, abusers in weather_abusers.items():
                if w not in target_weathers:
                    for a in abusers:
                        if a in species2idx:
                            logits[species2idx[a]] -= 4.0

            # 2. Boost setters matching user abuser weather
            if abuser_weathers and not active_weathers:
                for w in abuser_weathers:
                    for setter in weather_setters.get(w, []):
                        if setter in species2idx:
                            logits[species2idx[setter]] += 2.5

            # 3. Moderately boost target weather abusers, prioritizing non-overlapping types
            for w in target_weathers:
                for abuser in weather_abusers.get(w, []):
                    if abuser in species2idx:
                        abuser_types = pokemon_types.get(abuser, [])
                        # Encourage non-Fire abusers for Sun (e.g. Grass Chlorophyll, Protosynthesis)
                        if any(t in user_primary_types for t in abuser_types):
                            logits[species2idx[abuser]] += 0.5
                        else:
                            logits[species2idx[abuser]] += 1.8

        # Selection Loop enforcing Weather Setter & Type Diversity Caps
        probs = torch.softmax(logits, dim=0)
        sorted_indices = torch.argsort(probs, descending=True).tolist()

        recommended_teammates = []
        setter_count = 0
        type_counts = {}

        # Count types in user team
        for t in user_primary_types:
            type_counts[t] = type_counts.get(t, 0) + 1

        for idx in sorted_indices:
            if len(recommended_teammates) >= top_k:
                break

            species_name = idx2species[idx]
            spec_types = pokemon_types.get(species_name, [])

            # Check weather setter constraint (Max 1)
            is_setter = any(species_name in setters for setters in weather_setters.values())
            if is_setter and setter_count >= 1:
                continue

            # Check type overlap constraint (Max 2 of any single primary type on final team)
            exceeds_type_cap = False
            for t in spec_types:
                if type_counts.get(t, 0) >= 2:
                    exceeds_type_cap = True
                    break

            if exceeds_type_cap:
                continue

            # Accept species
            if is_setter:
                setter_count += 1

            for t in spec_types:
                type_counts[t] = type_counts.get(t, 0) + 1

            conf = probs[idx].item() * 100
            build = knowledge_base.get(species_name, {})

            recommended_teammates.append({
                "species": species_name,
                "item": get_most_frequent(build.get("items", {})),
                "ability": get_most_frequent(build.get("abilities", {})),
                "tera_type": get_most_frequent(build.get("tera_types", {})),
                "moves": get_top_n(build.get("moves", {}), 4),
                "role": "AI Recommendation",
                "confidence": f"{conf:.2f}%"
            })

    return {
        "user_pokemon": user_pokemon_output,
        "recommended_teammates": recommended_teammates
    }


if __name__ == "__main__":
    print("--- VGC Team Builder ---")
    user_input = input("Enter starter Pokémon separated by commas (e.g., Groudon, Incineroar): ")
    starters = [s.strip() for s in user_input.split(",") if s.strip()]

    if starters:
        result = generate_team_recommendations(starters)
        print("\nGenerated Team Output:\n")
        print(json.dumps(result, indent=2))