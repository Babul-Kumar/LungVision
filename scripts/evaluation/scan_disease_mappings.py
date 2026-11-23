import os
import re

unique_patterns = set()
for root, dirs, files in os.walk('.'):
    if any(skip in root for skip in ['.git', '__pycache__', '.venv', 'node_modules', '.pytest_cache']):
        continue
    for f in files:
        if f.endswith(('.py', '.ts', '.tsx', '.json')):
            p = os.path.join(root, f)
            try:
                with open(p, 'r', encoding='utf-8', errors='ignore') as fp:
                    content = fp.read()
                    if 'Atelectasis' in content and 'Consolidation' in content:
                        for m in re.findall(r'\[[A-Za-z0-9\s,\'\"_-]+\]', content):
                            if 'Atelectasis' in m and 'Cardiomegaly' in m:
                                cleaned = ' '.join(m.split())
                                if cleaned not in unique_patterns:
                                    unique_patterns.add(cleaned)
                                    print(p, ':', cleaned)
            except Exception:
                pass
