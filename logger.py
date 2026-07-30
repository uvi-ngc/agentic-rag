import sys

print("Running PDF Pipeline logger...", flush=True)
for line in sys.stdin:
    print(line, end="", flush=True)
