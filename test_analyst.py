import pandas as pd
from analyst import analyse

df = pd.read_csv('sleep_health_dataset.csv')

print("=== WITHOUT TARGET ===")
summary, plots = analyse(df, target_col=None)
print(f"Plots generated: {len(plots)}")
for p in plots:
    print(f"  - {p['title']}")

print(f"\nTop 10 relationships:")
for r in summary['top_features']:
    print(f"  {r['col_a']} vs {r['col_b']} — {r['test']} — p={r['p_value']} — {r['significance']}")

print(f"\nVIF scores:")
for v in summary.get('vif', []):
    print(f"  {v['column']}: {v['vif']} — {v['interpretation']}")

print("\n=== WITH TARGET ===")
summary2, _ = analyse(df, target_col='felt_rested')
print(f"Top features vs 'sales':")
for r in summary2['top_features']:
    print(f"  {r['col_a']} vs {r['col_b']} — {r['test']} — p={r['p_value']} — {r['significance']}")