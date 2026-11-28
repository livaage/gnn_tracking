#!/usr/bin/env python3
"""
Quick diagnostic to check if your training config has the slowdown fix enabled.
"""

import yaml
from pathlib import Path
import sys

def find_config_files():
    """Search for possible config files."""
    search_paths = [
        "hyperparameter_tuning",
        "model_exchange",
        "configs",
        "experiments",
        "scripts",
        ".",
    ]
    
    patterns = [
        "**/cms_acat*.yaml",
        "**/cms_acat*.yml",
        "**/cms_data*.yaml",
        "**/cms_data*.yml",
        "**/*gc*.yaml",
        "**/*gc*.yml",
    ]
    
    found_configs = []
    for search_path in search_paths:
        path = Path(search_path)
        if not path.exists():
            continue
        for pattern in patterns:
            found_configs.extend(path.glob(pattern))
    
    return list(set(found_configs))  # Remove duplicates

def check_config(config_path: Path):
    """Check if a config file has the normalization fix."""
    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"❌ Could not read {config_path}: {e}")
        return
    
    print(f"\n{'='*70}")
    print(f"📄 Config file: {config_path}")
    print(f"{'='*70}")
    
    # Navigate to loss function config
    loss_config = {}
    if isinstance(config, dict):
        loss_config = (
            config.get('model', {})
            .get('loss_functions', {})
            .get('edge', {})
        )
        
        # Alternative paths
        if not loss_config:
            loss_config = (
                config.get('model', {})
                .get('loss_fct', {})
            )
        if not loss_config:
            loss_config = config.get('loss_fct', {})
    
    if not loss_config:
        print("⚠️  Could not find loss function configuration")
        print("    Check if config structure matches expected format")
        return
    
    # Check critical settings
    normalize_emb = loss_config.get('normalize_embeddings', None)
    r_emb = loss_config.get('r_emb', None)
    rep_norm = loss_config.get('rep_normalization', None)
    debug_timing = loss_config.get('debug_timing', False)
    
    print("\n🔍 Critical Settings:")
    print(f"   ├─ normalize_embeddings: ", end="")
    if normalize_emb is None:
        print("NOT SET (will default to True) ✅")
    elif normalize_emb:
        print(f"{normalize_emb} ✅")
    else:
        print(f"{normalize_emb} ❌ THIS IS THE PROBLEM!")
        
    print(f"   ├─ r_emb: ", end="")
    if r_emb is None:
        print("NOT SET ⚠️")
    elif normalize_emb or normalize_emb is None:
        if 0.3 <= r_emb <= 1.2:
            print(f"{r_emb} ✅ (good for unit sphere)")
        else:
            print(f"{r_emb} ⚠️  (unusual for unit sphere, typical: 0.5-0.8)")
    else:
        print(f"{r_emb}")
    
    print(f"   ├─ rep_normalization: ", end="")
    if rep_norm is None:
        print("NOT SET (will default to 'n_hits_oi') ✅")
    elif rep_norm == "n_hits_oi":
        print(f"'{rep_norm}' ✅")
    elif rep_norm == "n_rep_edges":
        print(f"'{rep_norm}' ⚠️  (can cause instability, prefer 'n_hits_oi')")
    else:
        print(f"'{rep_norm}'")
    
    print(f"   └─ debug_timing: {debug_timing}")
    
    # Overall assessment
    print("\n📊 Overall Assessment:")
    if normalize_emb is False:
        print("   ❌ FIX NEEDED: Set 'normalize_embeddings: true' in your config")
        print("   This is causing your 10x slowdown!")
    elif normalize_emb or normalize_emb is None:
        print("   ✅ Normalization is enabled - slowdown fix is active!")
        if not debug_timing:
            print("   💡 Enable 'debug_timing: true' to verify it's working")
    
    # Show other relevant settings
    other_settings = {
        'max_num_neighbors': loss_config.get('max_num_neighbors'),
        'lw_repulsive': loss_config.get('lw_repulsive'),
        'pt_thld': loss_config.get('pt_thld'),
        'max_eta': loss_config.get('max_eta'),
    }
    
    print("\n⚙️  Other Settings:")
    for key, value in other_settings.items():
        if value is not None:
            print(f"   ├─ {key}: {value}")

def main():
    print("🔍 Searching for config files...")
    
    config_files = find_config_files()
    
    if not config_files:
        print("\n❌ No config files found!")
        print("\nPlease provide the path to your config file:")
        print("  python check_my_config.py /path/to/your/config.yaml")
        
        if len(sys.argv) > 1:
            config_path = Path(sys.argv[1])
            if config_path.exists():
                check_config(config_path)
            else:
                print(f"\n❌ File not found: {config_path}")
        return
    
    print(f"\n✅ Found {len(config_files)} config file(s)")
    
    for config_file in sorted(config_files):
        check_config(config_file)
    
    # Summary
    print(f"\n{'='*70}")
    print("📝 SUMMARY")
    print(f"{'='*70}")
    print("\nIf you see 'normalize_embeddings: false' above:")
    print("  1. Edit your config file")
    print("  2. Change 'normalize_embeddings: false' to 'normalize_embeddings: true'")
    print("  3. Add 'debug_timing: true' temporarily")
    print("  4. Run training and check logs for 'Embedding norms: mean=1.000'")
    print("\nIf all settings show ✅:")
    print("  1. The fix is already in your config!")
    print("  2. Enable 'debug_timing: true' to verify it's working")
    print("  3. Look for 'Embedding norms: mean=1.000' in your training logs")
    print("\nFor more details, see: SOLUTION_FOR_YOUR_SLOWDOWN.md")

if __name__ == "__main__":
    main()





