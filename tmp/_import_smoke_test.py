import importlib

modules = [
    'app.main',
    'app.arm',
    'app.ml_manager',
    'app.config',
    'app.models',
    'app.models_runtime',
    'app.eeg_acquition.acquire_eeg'
]

results = {}
for m in modules:
    try:
        importlib.import_module(m)
        results[m] = 'OK'
    except Exception as e:
        results[m] = f'ERROR: {type(e).__name__}: {e}'

for k, v in results.items():
    # print(f"{k}: {v}")
