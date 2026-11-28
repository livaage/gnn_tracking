#!/usr/bin/env python3
"""
Quick script to check if lw_repulsive needs adjustment.

Run this during training and it will tell you if the balance is good.
"""

def analyze_loss_balance(attractive, repulsive, lw_repulsive, target_ratio=None):
    """
    Analyze if attractive and repulsive losses are balanced.
    
    Args:
        attractive: Attractive loss value (unweighted)
        repulsive: Repulsive loss value (unweighted)
        lw_repulsive: Current weight for repulsive loss
        target_ratio: Your empirically determined optimal ratio (or None to just report)
    """
    weighted_repulsive = repulsive * lw_repulsive
    total = attractive + weighted_repulsive
    
    ratio = repulsive / attractive if attractive > 0 else float('inf')
    
    print("\n" + "=" * 60)
    print("LOSS BALANCE ANALYSIS")
    print("=" * 60)
    print(f"Attractive (unweighted):  {attractive:.3f}")
    print(f"Repulsive (unweighted):   {repulsive:.3f}")
    print(f"Current lw_repulsive:     {lw_repulsive:.2f}")
    print(f"Repulsive (weighted):     {weighted_repulsive:.3f}")
    print(f"Total loss:               {total:.3f}")
    print(f"\nCurrent ratio (rep/att):  {ratio:.2f}x")
    
    print("\n" + "-" * 60)
    
    if target_ratio is not None:
        print(f"Target ratio:             {target_ratio:.2f}x")
        
        if abs(ratio - target_ratio) / target_ratio < 0.2:  # Within 20%
            print("✓ RATIO MATCHES TARGET")
            print(f"   Current {ratio:.2f}x is close to target {target_ratio:.2f}x")
        else:
            # Calculate needed adjustment
            needed_lw = lw_repulsive * (target_ratio / ratio)
            print(f"⚠️  ADJUST TO MATCH TARGET")
            print(f"   Current ratio: {ratio:.2f}x")
            print(f"   Target ratio:  {target_ratio:.2f}x")
            print(f"   Recommended:   lw_repulsive = {needed_lw:.2f}")
    else:
        print("NO TARGET RATIO SET")
        print("   This ratio is just for reference.")
        print("   To find YOUR optimal ratio:")
        print("   1. Look at successful previous training runs")
        print("   2. Test different lw_repulsive values")
        print("   3. Choose based on validation performance, not loss values!")
    
    print("=" * 60)
    print()


# Example usage:
if __name__ == "__main__":
    print("\nExample 1: Good balance")
    analyze_loss_balance(attractive=1.5, repulsive=12.0, lw_repulsive=1.0)
    
    print("\nExample 2: Repulsive too weak (common with normalized embeddings)")
    analyze_loss_balance(attractive=2.0, repulsive=3.0, lw_repulsive=1.0)
    
    print("\nExample 3: Repulsive too strong")
    analyze_loss_balance(attractive=0.5, repulsive=50.0, lw_repulsive=1.0)
    
    print("\n" + "="*60)
    print("HOW TO USE WITH YOUR TRAINING:")
    print("="*60)
    print("""
    1. Look at your training logs for values like:
       attractive_train: X.XX
       repulsive_train: Y.YY
    
    2. Run this script with your values:
       python check_loss_balance.py
       # Then modify the code above with your actual values
    
    3. Or use it programmatically:
       from check_loss_balance import analyze_loss_balance
       analyze_loss_balance(
           attractive=your_attractive_value,
           repulsive=your_repulsive_value,
           lw_repulsive=your_current_weight
       )
    """)

