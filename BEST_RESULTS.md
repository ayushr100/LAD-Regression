### Equal Width (with updated FP Growth, no use of normalized_support column of rules)
```python
Method: equal_width, Parameter: 20
Thresholds : [ 7.25  9.5  11.75 14.   16.25 18.5  20.75 23.   25.25 27.5  29.75 32.
Found 38 rule files.
Total unique rules loaded: 49170
Binary pattern feature matrix shape: (506, 20000)
Step 1: Removing patterns with low or high support...
Remaining patterns after support filtering: 19974
Step 2: Removing duplicate patterns...
Remaining patterns after duplicate removal: 15252
Step 4: Removing perfectly correlated patterns...
Remaining patterns after redundancy removal: 11687
After preprocessing, Binary pattern feature matrix shape: (506, 11687)
Average MSE: 10.227905786337061
Average MAE: 2.340361834819409
Average R²: 0.8738854527900486
```

### KMeans (with updated FP Growth, no use of normalized_support column of rules)
```python
Method: kmeans, Parameter: 20
Thresholds : [ 6.3  9.5 12.3 14.3 16.3 18.2 19.6 20.8 22.4 23.9 25.3 28.1 30.3 32.2
Found 38 rule files.
Total unique rules loaded: 176292
Binary pattern feature matrix shape: (506, 20000)
Step 1: Removing patterns with low or high support...
Remaining patterns after support filtering: 19999
Step 2: Removing duplicate patterns...
Remaining patterns after duplicate removal: 15528
Step 4: Removing perfectly correlated patterns...
Remaining patterns after redundancy removal: 12898
After preprocessing, Binary pattern feature matrix shape: (506, 12898)
Average MSE: 10.176119225113121
Average MAE: 2.3219717344028554
Average R²: 0.8770500363457658
```

### Percentage Standard Deviation (with Old FP Growth, no use of normalized_support column of rules)
```python
Method: percentage_std, Parameter: 0.02
Thresholds : [ 5.3   5.95  6.75  7.3   7.8   8.2   8.6   9.15  9.85 10.3  10.7  11.15
Found 164 rule files.
Total unique rules loaded: 2651398
Binary pattern feature matrix shape: (506, 20000)
Step 1: Removing patterns with low or high support...
Remaining patterns after support filtering: 14120
Step 2: Removing duplicate patterns...
Remaining patterns after duplicate removal: 11030
Step 4: Removing perfectly correlated patterns...
Remaining patterns after redundancy removal: 10843
After preprocessing, Binary pattern feature matrix shape: (506, 10843)
Average MSE: 10.934761594849343
Average MAE: 2.329826610202449
Average R²: 0.8670457300769966
```

### Quantile (with Old FP Growth, no use of normalized_support column of rules)
```python
Method: quantile, Parameter: 0.1
Thresholds : [12.86 15.4  18.29 19.9  21.6  22.9  24.41 28.7  35.04]
Found 18 rule files.
Total unique rules loaded: 324152
Binary pattern feature matrix shape: (506, 20000)
Step 1: Removing patterns with low or high support...
Remaining patterns after support filtering: 19684
Step 2: Removing duplicate patterns...
Remaining patterns after duplicate removal: 14016
Step 4: Removing perfectly correlated patterns...
Remaining patterns after redundancy removal: 11528
After preprocessing, Binary pattern feature matrix shape: (506, 11528)
Average MSE: 19.89645505635227
Average MAE: 3.328145460192819
Average R²: 0.7613275117473116
```