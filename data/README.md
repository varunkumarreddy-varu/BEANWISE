# BEANWISE Dataset Information & Acquisition Notes

## 1. Dataset Overview & Source

The **Dry Bean Dataset** is hosted on the **UCI Machine Learning Repository** (Dataset ID: 602).
- **Original Source Citation:**  
  *Koklu, M., & Ozkan, I. A. (2020).* Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507. [DOI: 10.1016/j.compag.2020.105507](https://doi.org/10.1016/j.compag.2020.105507)
- **Direct UCI Repository URL:**  
  [https://archive.ics.uci.edu/dataset/602/dry+bean+dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
- **Direct Download Link:**  
  [https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip](https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip)

---

## 2. Dataset Structure in this Repository

```
data/
├── raw/                                # Original, unmodified UCI source files
│   ├── Dry_Bean_Dataset.xlsx           # Excel format (13,611 raw records, 16 features + Class)
│   ├── Dry_Bean_Dataset.arff           # Weka ARFF format
│   └── Dry_Bean_Dataset.txt            # Original dataset description and feature keys
│
├── processed/                          # Production-cleaned and partitioned data
│   ├── cleaned_dry_beans.csv           # Deduplicated dataset (13,543 records, 68 exact duplicates removed)
│   ├── feature_engineering_analysis.csv# 22-column dataset (16 raw + 6 domain engineered ratios)
│   └── split_metadata.json             # Stratified 70/15/15 split partitions (Train: 9479, Val: 2032, Test: 2032)
│
└── README.md                           # This file
```

---

## 3. Seven Target Commercial Bean Cultivars

| Cultivar | Class Name | Description & Visual Characteristics |
| :--- | :--- | :--- |
| **Seker** | `SEKER` | Small, round, white/cream dry bean with high sphericity and roundness. |
| **Barbunya** | `BARBUNYA` | Medium oval bean with distinct red/brown mottled specks (borlotti style). |
| **Bombay** | `BOMBAY` | Very large, flat white bean with the highest surface area and perimeter in the dataset. |
| **Cali** | `CALI` | Large kidney-shaped bean with deep reddish-brown color. |
| **Horoz** | `HOROZ` | Elongated, cylindrical white bean with very high aspect ratio and eccentricity. |
| **Sira** | `SIRA` | Medium-small white bean, structurally similar to Dermason but slightly more oval. |
| **Dermason** | `DERMASON` | Small, slightly flattened white bean, widely cultivated in Turkey. |

---

## 4. Input Morphological Features (16 Computer Vision Dimensions)

All features are extracted using high-resolution computer vision imaging:

1. **`Area`**: Number of pixels within the bean boundary (pixel area).
2. **`Perimeter`**: Circumference length along the bean border (pixels).
3. **`MajorAxisLength`**: Longest line drawn across the bean body (pixels).
4. **`MinorAxisLength`**: Longest line perpendicular to the major axis (pixels).
5. **`AspectRation`**: Ratio between Major Axis Length and Minor Axis Length ($L_{maj} / L_{min}$).
6. **`Eccentricity`**: Eccentricity of the equivalent ellipse ($0 \le e < 1$).
7. **`ConvexArea`**: Number of pixels in the smallest convex polygon bounding the bean ($A_{cvx} \ge A$).
8. **`EquivDiameter`**: Diameter of a circle with equivalent area ($\sqrt{4A / \pi}$).
9. **`Extent`**: Ratio of bean area to bounding box area ($A / (W \times H)$).
10. **`Solidity`**: Ratio of bean area to convex area ($A / A_{cvx}$).
11. **`roundness`**: Circularity factor computed as $(4\pi \cdot A) / P^2$.
12. **`Compactness`**: Object roundness index computed as $D_{equiv} / L_{maj}$.
13. **`ShapeFactor1`**: First morphological shape factor ($L_{maj} / A$).
14. **`ShapeFactor2`**: Second morphological shape factor ($L_{min} / A$).
15. **`ShapeFactor3`**: Third morphological shape factor ($A / (\pi \cdot (L_{maj}/2)^2)$).
16. **`ShapeFactor4`**: Fourth morphological shape factor ($A / (\pi \cdot (L_{maj}/2) \cdot (L_{min}/2))$).

---

## 5. Domain-Engineered Features (6 Additional Ratios)

The production inference pipeline computes 6 domain ratios to enhance boundary separation between overlapping classes (e.g. Dermason vs Sira):
- **`Area_to_Perimeter`**: $A / P$
- **`Axis_Ratio`**: $L_{maj} / L_{min}$
- **`Axis_Difference`**: $L_{maj} - L_{min}$
- **`Convex_Area_Ratio`**: $A_{cvx} / A$
- **`Compactness_Roundness_Ratio`**: $\text{Compactness} / \text{roundness}$
- **`EquivDiameter_to_MajorAxis`**: $D_{equiv} / L_{maj}$
