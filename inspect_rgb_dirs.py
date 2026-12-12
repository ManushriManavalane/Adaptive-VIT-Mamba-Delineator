import os

dataset_root = r"d:/3rd sem mtech project/Dataset1"
categories = ['dowel', 'metal_nut', 'screw', 'cable_gland', 'cable', 'tire']

for cat in os.listdir(dataset_root):
    if cat not in categories:
        continue
    cat_path = os.path.join(dataset_root, cat)
    inner = os.path.join(cat_path, cat)
    base_search = inner if os.path.isdir(inner) else cat_path
    print('Category:', cat, 'search base:', base_search)
    for dirpath, dirnames, filenames in os.walk(base_search):
        if os.path.basename(dirpath).lower() == 'rgb':
            print('  found rgb dir:', dirpath)
            parent = os.path.dirname(dirpath)
            print('    siblings:', os.listdir(parent))
