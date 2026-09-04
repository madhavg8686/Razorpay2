"""
Simple test script to verify the fraud detection system setup.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    try:
        from config import Config
        print("✓ Config imported")
        
        from data_loader import DataLoader
        print("✓ DataLoader imported")
        
        from features import FeatureEngineer
        print("✓ FeatureEngineer imported")
        
        from models import FraudDetectionModel
        print("✓ FraudDetectionModel imported")
        
        from train import FraudDetectionTrainer
        print("✓ FraudDetectionTrainer imported")
        
        from evaluate import ModelEvaluator
        print("✓ ModelEvaluator imported")
        
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_config():
    """Test configuration loading."""
    print("\nTesting configuration...")
    try:
        from config import Config
        config = Config("config.yaml")
        
        # Test config access
        model_type = config.get('model.model_type')
        print(f"✓ Config loaded - Model type: {model_type}")
        
        n_samples = config.get('data.n_samples')
        print(f"✓ Data samples configured: {n_samples}")
        
        return True
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False


def test_data_loader():
    """Test data loader and generation."""
    print("\nTesting data generation...")
    try:
        from config import Config
        from data_loader import DataLoader
        
        config = Config("config.yaml")
        data_loader = DataLoader(config)
        
        # Try to generate small sample
        df = data_loader.generate_sample_data()
        
        print(f"✓ Generated {len(df)} transactions")
        print(f"✓ Fraud rate: {df['is_fraud'].mean():.4f}")
        print(f"✓ Columns: {len(df.columns)}")
        
        return True
    except Exception as e:
        print(f"✗ Data loader test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("Fraud Detection System - Setup Verification")
    print("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Configuration", test_config),
        ("Data Generation", test_data_loader),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"✗ Test '{name}' crashed: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n✓ All tests passed! System is ready to run.")
        print("\nTo start the full pipeline, run:")
        print("  python main.py")
        return 0
    else:
        print("\n✗ Some tests failed. Check errors above.")
        print("\nTroubleshooting:")
        print("  1. Install dependencies: pip install -r requirements.txt")
        print("  2. Check Python version (3.8+)")
        print("  3. Verify config.yaml exists")
        return 1


if __name__ == '__main__':
    sys.exit(main())
