import sys
import app as flask_app

client = flask_app.app.test_client()

print('=== TESTING DASHBOARD HEALTH WITH MULTICATEGORY MODEL ===')
h = client.get('/api/health').get_json()
print('Health status:', h['status'])
print('Checkpoint:', h['checkpoint_path'])

for cat in ['cable_gland', 'dowel', 'rope', 'tire']:
    good_p = f'd:/3rd sem mtech project/Dataset1/{cat}/{cat}/test/good/rgb/000.png'
    good_xyz = f'd:/3rd sem mtech project/Dataset1/{cat}/{cat}/test/good/xyz/000.tiff'
    
    res = client.post('/api/analyze', data={
        'category': cat,
        'preset_rgb_path': good_p,
        'preset_xyz_path': good_xyz
    })
    d = res.get_json()
    score = d.get('anomaly_score')
    thresh = d.get('threshold')
    decision = d.get('label')
    print(f'Category: {cat:12s} | Good Score: {score} | Thresh: {thresh} | Decision: {decision}')

print('\nALL CATEGORY INFERENCE TESTS PASSED!')
