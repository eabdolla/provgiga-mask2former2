"""
Filter out large diffuse plaques from annotations_precollapse.json
Saves the result as LD_eliminated.json
"""

import json

# Load annotations
with open("annotations_precollapse.json", "r") as f:
    data = json.load(f)

# Large diffuse has category_id = 3
LARGE_DIFFUSE_ID = 3

# Filter out annotations with large diffuse category
original_anno_count = len(data["annotations"])
data["annotations"] = [
    anno for anno in data["annotations"]
    if anno["category_id"] != LARGE_DIFFUSE_ID
]
filtered_anno_count = len(data["annotations"])

# Remove large diffuse from categories list
data["categories"] = [
    cat for cat in data["categories"]
    if cat["id"] != LARGE_DIFFUSE_ID
]

# Save filtered annotations
with open("LD_eliminated.json", "w") as f:
    json.dump(data, f, indent=2)

print(f"Original annotations: {original_anno_count}")
print(f"After filtering: {filtered_anno_count}")
print(f"Removed: {original_anno_count - filtered_anno_count} large diffuse annotations")
print(f"Saved to LD_eliminated.json")
