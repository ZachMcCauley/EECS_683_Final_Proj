Prerequisite: python installed in local environment with ability to run python files

Running Feature Extraction Tool:
  1. Download repository
  2. Insert Verilog Netlist files in netlists subfolder (or use design8.v or design48.v)
  3. Run the tool using python: ```python main.py <netlist.v>```
netlist CSV file should appear be created in the same directory as main.py

Running Trojan Detection Algorithm:
1. Case A: Trojan info file is avaliable (as in Trojan_info_design8.txt and Trojan_info_design48.txt)
    1. Run the feature extraction tool using python: "python main.py <netlist.v> --trojan-info netlists/Trojan_info_<netlist.txt>"
    2. The resulting CSV file should be in the same directory as detect.py, keep it there.
    3. Run the trojan detection tool using python: "python detect.py <netlist.csv>".
      a. Multiple CSVs can be listed at one time separated by a space; alternatively omit filenames to default to design8.csv and design48.csv
    4. A results table (TP, FP, FN, TN, precision, recall, F1, FNR, FPR for K-means, GMM, Isolation Forest, and LOF) prints to the console
    and is scored against the known trojan nets. A <netlist>_detected.csv file with each net's predicted label (0 for normal, 1 for trojan) 
    appears in the same directory as detect.py

2. Case b: No Trojan info file is avaliable
    1. Run the feature extraction tool using python: "python main.py <netlist.v>". 
    The resulting CSV has all 32 features but no label column (normal vs trojan)
    2. The resulting CSV file should be in the same directory as detect.py, keep it there.
    3. Run the trojan detection tool using python: "python detect.py <netlist.csv>".
    4. The detector prints the number of nets in the design, along with the number of nets flagged as trojan
    by K-means and GMM. A <netlist>_detected.csv file with each net's predicted label (0 for normal, 1 for trojan) 
    appears in the same directory as detect.py
