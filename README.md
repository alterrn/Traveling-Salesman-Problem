# 50-City TSP: Baselines, Simulated Annealing and Genetic Algorithm

# How to Run

1.  Open the project folder in Visual Studio Code (File > Open Folder).

2. Open a terminal (Terminal > New Terminal).

3. Run:

    py -m pip install -r requirements.txt  #Download the required libraries
    py tests.py #Run test for all algorithmm 
    py. run_experiments.py #Run the experiment in order.

# Project files

The file Python_project include all the required files for the project. It include:

1. Dataset : A folder named `data` that contain the dataset file `tsp50_cities.csv` and can be accessed through the path `data/tsp50_cities.csv`

2. Data-processing utilities : Include the data processing utility in Task B. 
File name: `data_utils.py`

3. Baselines : Include the baseline in Task B. 
File name: `baselines.py`

4. SA implementation : Store the utility function of SA and the algorithm implementation. 
File name: `simulated_annealing.py`

5. GA implementation : Define the Genetic Algoritm implementation. 
File name: `genetic_algorithm.py`

6. Tests: Define functions that tests the validity of the initial baselines, SA algorithm and GA algorithm. 
File name: `tests.py`

7. Experiment runner: Run all the experiment and simulation in order. Run the final comparison experiments.
File name: `run_experiments.py`

8. Visualization Code: Define function to visualize the result of experiment, which include graph, table and results. 
File name: `visualization.py`

9. README: `README.md`

10. Dependency list: List the requirement for the program.
File name: `requirement.txt`

# Note: IF ERROR HAPPENS

Try this: 

1. Make sure the folder opened in VS Code is  `Python_project`.
2. Check if all required library is downloaded.