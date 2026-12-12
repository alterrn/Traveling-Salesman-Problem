# 50-City TSP: Baselines, Simulated Annealing and Genetic Algorithm

# How to Run

1.  Open the project folder in Visual Studio Code (File > Open Folder).

2. Open a terminal (Terminal > New Terminal).

3. Run:

    py -m pip install -r requirements.txt  #Download the required libraries
    py tests.py #Run test for all algorithmm 
    py. run_experiments.py #Run the experiment in order.

# Project files

The `Python_project` folder contains the following files and folders required for the project:

1. Dataset: Contains the supplied 50-city TSP dataset. File path: `data/tsp50_cities.csv`

2. Data-processing utilities: Contains the data processing, distance calculation and route validation functions required in Task B. File name: `data_utils.py`

3. Baselines: Implements the random and nearest-neighbour baseline algorithms required in Task B. File name: `baselines.py`

4. SA implementation: Contains the utility functions and implementation of Simulated Annealing. File name: `simulated_annealing.py`

5. GA implementation: Contains the utility functions and implementation of the Genetic Algorithm. File name: `genetic_algorithm.py`

6. Tests: Contains automated tests for data validation, baselines, SA and GA. File name: `tests.py`

7. Experiment runner: Executes the experiments and simulations in sequence. File name: `run_experiments.py`

8. Visualization code: Contains functions for visualizing routes, search behaviour and experimental results. File name: `visualization.py`

9. Supplementary evidence generation: Generates additional visualizations using the existing dataset and saved experimental results. File name: `generate_evidence.py`

10. README: Provides project information and execution instructions. File name: `README.md`

11. Dependency list: Lists the Python libraries required to run the project. File name: `requirements.txt`

12. Results: Contains the original experimental outputs, including CSV files, graphs and worked examples. Folder name: `results`

13. Experimental Evidence: Contains the organized experimental evidence for submission. Refer to `ExperimentalEvidence_Index.txt` for file descriptions. Folder name: `Experimental Evidence`

# Note: IF AN ERROR OCCURS

Try the following:

1. Ensure the folder opened in VS Code is `Python_project`.  
2. Ensure the correct Python interpreter is selected.  
3. Check that all required libraries are installed.  
4. Ensure the dataset is located at `data/tsp50_cities.csv`.  
5. Ensure the saved experimental results are available before running `generate_evidence.py`.