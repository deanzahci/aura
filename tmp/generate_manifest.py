import os, joblib, json
from models.mi_v3.features import feature_names

cache = os.path.join('models','mi_v3','cache','demo_fbcsp')
# print('cache:', cache)
sel = joblib.load(os.path.join(cache,'selected_names.joblib'))
# print('selected len', len(sel))
sc = joblib.load(os.path.join(cache,'scaler.joblib'))
# print('scaler n_features_in_', getattr(sc,'n_features_in_', None))
fe = joblib.load(os.path.join(cache,'features.joblib'))
# print('features.shape', getattr(fe,'shape', None))
# determine n_channels from features length minus CSP (if any). We know canonical feature_names(nch)=140 when nch=7
# Try nch from 4..14
found=None
for nch in range(2,13):
    names = feature_names(nch)
    # check possible CSP components as remainder
    for csp in range(0,13):
        if len(names)+csp == fe.shape[1]:
            found=(nch,csp)
            break
    if found:
        break
if not found:
    # fallback assume nch=7
    nch=7
    csp = fe.shape[1]-len(feature_names(nch))
else:
    nch,csp = found
# print('inferred nch,csp', nch,csp)
# build full names
full_names = feature_names(nch) + [f"CSP_{i}" for i in range(csp)]
# map sel names to indices
sel_idx=[]
not_found=[]
for name in sel:
    try:
        ix = full_names.index(name)
        sel_idx.append(ix)
    except ValueError:
        not_found.append(name)
# print('mapped indices len', len(sel_idx), 'not_found len', len(not_found))
if len(not_found):
    # print('not found sample:', not_found[:20])
# verify match with scaler
ok = (len(sel_idx) == getattr(sc,'n_features_in_', None))
# print('indices match scaler:', ok)
# save manifest
manifest = {
    'n_channels': nch,
    'csp_components': csp,
    'feature_order': full_names,
    'selected_names': sel,
    'selected_indices': sel_idx,
    'scaler_n_features_in': getattr(sc,'n_features_in_', None)
}
with open(os.path.join(cache,'manifest.json'),'w') as f:
    json.dump(manifest,f,indent=2)
# print('manifest written to', os.path.join(cache,'manifest.json'))
