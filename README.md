# Load Flow of a Three-Bus System (Newton-Raphson and Gauss-Seidel)

Python program that solves the load flow of a three-bus power system using the **Newton-Raphson** and **Gauss-Seidel** methods, and compares the two.

Course: Electric Machine and Drives (AVE 4403)
Submitted by: Arnob Chakraborty (ID: 25024026)
Submitted to: Lecturer Ihtesham Ibn Malek

## What the program does

- Builds the Y-bus matrix
- Solves the load flow with Newton-Raphson (Jacobian, mismatches, updates)
- Solves the same system with Gauss-Seidel
- Finds bus voltages, line flows, line losses and efficiency
- Finds total generation, total load, total loss and system efficiency
- Compares the two methods
- Shows all graphs in one window

## System

| Bus | Type  | Data               |
|-----|-------|--------------------|
| 1   | Slack | V = 1.05 ∠ 0°      |
| 2   | PQ    | Load 400 MW, 250 Mvar |
| 3   | PV    | P = 200 MW, \|V\| = 1.04 |

Base values: 100 MVA and 10 kV.

## How to run

1. Install Python 3.
2. Install the libraries:

   ```
   pip install numpy matplotlib
   ```

3. Run the program:

   ```
   python 3bus_LoadFlow_assignment.py
   ```

Results are printed in the console and the graphs open in one window.

## Results

| | Newton-Raphson | Gauss-Seidel |
|---|---|---|
| Iterations | 3 | 15 |
| \|V2\| (pu) | 0.97168 | 0.97168 |
| δ2 (deg) | -2.6965 | -2.6965 |
| δ3 (deg) | -0.4988 | -0.4988 |
| Total loss (MW) | 18.42 | 18.42 |
| System efficiency | 95.60 % | 95.60 % |

Both methods give the same answer. Newton-Raphson needs far fewer iterations, but it has to build the Jacobian each time. Gauss-Seidel is simpler but slower.

## Graphs

The program shows all graphs in one window:

![Load flow graphs](Figure.png)

## Files

- `3bus_LoadFlow_assignment` – the Python program
- `Figure.png` – picture of the graphs shown in this README
- `3bus_LoadFlow_assignment_Report.docx` – the report 
