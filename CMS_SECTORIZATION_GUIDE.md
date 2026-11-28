# CMS Sectorization Implementation

## What Was Added

I've implemented sectorization for `CMSPointCloudBuilder` matching the TrackML implementation.

## New Methods

### `sector_hits(hits, sector_id)`
- Divides detector into phi sectors using u/v coordinates
- Rotates hits into sector coordinate system
- Selects hits within sector wedge
- Assigns particles to sectors (when >50% of hits in that sector)
- Creates extended sectors with boundary margins

### `_process_sectors(hits, evtid)`
- Loops through all n_sectors
- Calls `sector_hits` for each sector
- Saves each sector as separate file (e.g., `data_0_s0.pt`, `data_0_s1.pt`, etc.)
- Collects statistics

## How to Use

### Example 1: Build Point Clouds with 8 Sectors

```python
from gnn_tracking.preprocessing.point_cloud_builder import CMSPointCloudBuilder

builder = CMSPointCloudBuilder(
    indir="/path/to/cms/root/files",
    outdir="/path/to/output",
    detector_config="/path/to/detector.csv",
    n_sectors=8,          # Divide into 8 phi sectors
    sector_di=0.0001,     # Intercept offset for extended sectors
    sector_ds=1.1,        # Slope multiplier for extended sectors
    pixel_only=True,
    redo=True,
)

# This will create: data_0_s0.pt, data_0_s1.pt, ..., data_0_s7.pt
builder.process(start=0, stop=100)
```

### Example 2: No Sectorization (Original Behavior)

```python
builder = CMSPointCloudBuilder(
    ...,
    n_sectors=1,  # No sectorization
)

# This will create: data_0_s0.pt (single file per event)
builder.process(start=0, stop=100)
```

## Parameters

### `n_sectors`
- Number of sectors to divide the detector into
- Common values: 1 (no sectorization), 8, 16, 32
- More sectors = smaller point clouds, faster training
- Must be balanced with having enough context for tracking

### `sector_di` (default: 0.0001)
- Intercept offset for extended sector boundaries
- Larger values = more overlap between sectors
- Helps ensure particles at sector boundaries aren't lost

### `sector_ds` (default: 1.1)
- Slope multiplier for extended sector boundaries
- 1.1 means 10% overlap on each side
- Larger values = more hits per sector (but redundancy)

## How It Works

### Coordinate System

Uses u/v coordinates (already in your CMS data):
```
u = x / (x² + y²)
v = y / (x² + y²)
```

These are detector-agnostic coordinates that work for both barrel and endcap.

### Sector Division

For n_sectors, divides 2π into n_sectors wedges:
- Sector 0: 0 to 2π/n
- Sector 1: 2π/n to 4π/n
- etc.

### Extended Sectors

Each sector includes:
1. **Core sector**: Hits strictly within the wedge
2. **Extended sector**: Core + boundary regions (controlled by sector_di, sector_ds)

This ensures particles near boundaries aren't lost.

### Particle Assignment

A particle is assigned to a sector if:
- >50% of its hits are in that sector's core region
- Hits from that particle in the extended region get the sector label
- Hits from other particles in extended region get sector = -1 (not assigned)

## Output Files

With `n_sectors=8`, for event 0 you get:
```
data_0_s0.pt  # Sector 0
data_0_s1.pt  # Sector 1
...
data_0_s7.pt  # Sector 7
```

Each file contains:
- Hits in that sector (extended region)
- `sector` column indicating particle assignment
- All other features (x, y, z, particle_id, etc.)

## Benefits of Sectorization

1. **Smaller point clouds** - Each sector has ~1/n_sectors of the total hits
2. **Faster training** - radius_graph scales as O(N²), so smaller N is much faster
3. **Parallelizable** - Can process sectors independently
4. **Memory efficient** - Load one sector at a time

## Recommended Settings for CMS

Based on CMS detector geometry:

```python
CMSPointCloudBuilder(
    n_sectors=8,      # Good balance for CMS
    sector_di=0.0001, # Small overlap
    sector_ds=1.1,    # 10% boundary margin
    pixel_only=True,  # Typical for tracking
)
```

## Usage in Training

Your data loader will automatically load the sector files. Each sector is treated as an independent graph during training.

## Testing

To test the implementation:

```python
# Build a few events with sectorization
builder = CMSPointCloudBuilder(
    indir="your/indir",
    outdir="your/outdir",
    detector_config="your/detector.csv",
    n_sectors=8,
    measurement_mode=True,  # Collect statistics
)

builder.process(start=0, stop=10)

# Check the measurements
print(builder.get_measurements())
```

This will show you the sector statistics (hits per sector, overlap ratios, etc.).


