import os
import sys
from pipeline import DisasterInferenceEngine

def test_all():
    engine = DisasterInferenceEngine()
    presets = ['flood_sample.jpg', 'fire_sample.jpg', 'collapse_sample.jpg', 'traffic_sample.jpg', 'normal_sample.jpg']
    print("\n" + "="*80)
    print("DEMO PRESET EVALUATION")
    print("="*80)
    for p in presets:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'demo_presets', p)
        if not os.path.exists(path):
            print(f"Missing {path}")
            continue
        res = engine.process_image(path)
        print(f"Preset: {p:<18} -> Type: {res['disaster_type']:<18} ({res['confidence']:5.1f}%) | Persons: {res['person_count']} | Cars: {res['car_count']} | Threat: {res['tactical']['severity_code']} - {res['tactical']['severity_title']}")

if __name__ == '__main__':
    test_all()
