import os
import joblib
from models.mi_v3.infer import FBcspDeployer


def test_predict_from_features_demo_cache():
    cache = os.path.join('models', 'mi_v3', 'cache', 'demo_fbcsp')
    manifest_path = os.path.join(cache, 'manifest.json')
    assert os.path.exists(manifest_path), 'manifest.json must exist in demo cache'
    fullX = joblib.load(os.path.join(cache, 'features.joblib'))
    deploy = FBcspDeployer(cache)
    preds = deploy.predict_from_features(fullX[:10])
    assert len(preds) == 10
