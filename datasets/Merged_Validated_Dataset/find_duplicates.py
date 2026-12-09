import json

def find_duplicates(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading JSON: {e}")
        return

    seen = set()
    duplicate_ids = []

    for item in data:
        # Create a copy without the 'id' field
        item_copy = item.copy()
        if 'id' in item_copy:
            del item_copy['id']
        
        # Convert dict to a string representation to make it hashable
        item_str = json.dumps(item_copy, sort_keys=True)
        
        if item_str in seen:
            duplicate_ids.append(item.get('id'))
        else:
            seen.add(item_str)
            
    print(f"Found {len(duplicate_ids)} duplicate entries based on data attributes.")
    print("Duplicate IDs:")
    # Print in a readable format, maybe comma separated if there are many
    print(duplicate_ids)

if __name__ == "__main__":
    find_duplicates('merged_all_5_datasets.json')
