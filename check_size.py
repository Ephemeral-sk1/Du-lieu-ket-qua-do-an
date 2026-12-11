import os, cv2

root = r"D:\BKU\doxan\Newfolder\MidAir_PatchCore_Project\datasets\MidAir_Split"
seen = set()
for d, _, files in os.walk(root):
    for f in sorted(files):
        key = f.split("_")[0]          # sunny1, sunny2, ..., foggy10, ple1...
        if key in seen:
            continue
        seen.add(key)
        p = os.path.join(d, f)
        print(f"{key:14s} {cv2.imread(p).shape}  {os.path.getsize(p)//1024} KB")