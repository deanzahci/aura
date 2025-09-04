import joblib, os, sys
# Make repo root importable
sys.path.insert(0, os.getcwd())
P = os.path.join('models','mi_v3','cache','demo_fbcsp')
# print('cache dir:', P)
files = ["model.joblib","best_model.joblib","scaler.joblib","selected_names.joblib","features.joblib"]
# print('exists:', {f: os.path.exists(os.path.join(P,f)) for f in files})

# Load scaler
scaler_path = os.path.join(P,'scaler.joblib')
if os.path.exists(scaler_path):
    sc = joblib.load(scaler_path)
    # print('scaler n_features_in_ =', getattr(sc,'n_features_in_', None))
else:
    # print('no scaler')

# Load selected names
sel_path = os.path.join(P,'selected_names.joblib')
sel = None
if os.path.exists(sel_path):
    sel = joblib.load(sel_path)
    try:
        # print('selected type:', type(sel), 'len=', len(sel))
        # print('selected sample (first 40):', sel[:40])
    except Exception as e:
        # print('selected load but could not print len/sample:', e)
else:
    # print('no selected_names')

# Load features artifact
fe_path = os.path.join(P,'features.joblib')
if os.path.exists(fe_path):
    fe = joblib.load(fe_path)
    # print('features artifact type:', type(fe))
    if isinstance(fe, dict):
        # print('features keys:', list(fe.keys()))
        # try common keys
        if 'X' in fe:
            X = fe['X']
            # print('X.shape =', getattr(X,'shape', None))
        if 'meta' in fe:
            # print('meta keys:', list(fe['meta'].keys()))
    else:
        # print('features shape:', getattr(fe,'shape', None))
else:
    # print('no features.joblib')

# Try to import canonical feature_names
try:
    from models.mi_v3 import features as featmod
    # guess channels from features if possible
    guessed_nch = None
    if isinstance(fe, dict) and 'n_channels' in fe.get('meta', {}):
        guessed_nch = fe['meta']['n_channels']
    # fallback to 7 if unknown (common in this project)
    if guessed_nch is None:
        guessed_nch = 7
    names = featmod.feature_names(guessed_nch)
    # print('canonical feature_names length for nch=%d: %d' % (guessed_nch, len(names)))
    # print('canonical first 30:', names[:30])
except Exception as e:
    # print('could not import feature_names:', e)

# Done
# print('probe complete')
