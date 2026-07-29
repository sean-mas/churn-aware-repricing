# Best Practices for Simulations with SymPy and Mesa

This document outlines best practices for building simulation models using `sympy` (Symbolic Python) and `mesa` (Agent-Based Modeling).

## 1. Project Organization (uv)

*   **Reproducibility**: Use `uv` to manage dependencies. Always commit `uv.lock` to ensure reproducible environments.
*   **Structure**: Keep your simulation code modular.
    *   `src/`: Source code.
        *   `agents.py`: Agent definitions.
        *   `model.py`: Model definition and scheduler using Mesa.
        *   `math_rules.py`: SymPy definitions and derivations.
    *   `experiments/`: Scripts to run simulations and analyze results.
    *   `notebooks/`: Jupyter notebooks for exploratory analysis.

## 2. Using SymPy for Mathematical Modeling

SymPy is excellent for defining the theoretical underpinnings of your model clearly and symbolically.

*   **Symbolic Definitions**: Define your equations, parameters, and transition functions symbolically in a dedicated module (e.g., `math_rules.py`). This serves as documentation and code.
*   **Derivations**: Use SymPy to derive necessary formulas (e.g., derivatives, simplifications) rather than doing it by hand.
*   **Lambdify for Performance**: SymPy expressions are slow to evaluate in a loop. Use `sympy.lambdify` to convert symbolic expressions into fast NumPy/Python functions before running the simulation.
    ```python
    import sympy
    from sympy import symbols, lambdify

    x, y = symbols('x y')
    expr = x**2 + y
    fast_func = lambdify((x, y), expr, modules='numpy')
    ```

## 3. Using Mesa for Agent-Based Modeling

Mesa provides the framework for agents, space, and time.

*   **Agent Design**: Keep agents focused. Their `step()` method should represent one discrete time step of behavior.
*   **Separation of Logic**: If an agent's behavior is governed by a complex mathematical rule, define that rule in SymPy, lambdify it, and call the fast function inside the agent's `step()` method.
*   **Data Collection**: Use Mesa's `DataCollector` to track model-level and agent-level variables. This is crucial for analysis.
*   **Batch Running**: Use `mesa.batchrunner` for parameter sweeps and sensitivity analysis.

## 4. Workflow Integration

1.  **Define Rules**: Write the laws of your system in SymPy.
2.  **Compile**: Generate efficient functions (lambdify).
3.  **Simulate**: Inject these functions into your Mesa Agent/Model classes.
4.  **Analyze**: Collect data and use Pandas/Matplotlib/Seaborn to visualize.

## 5. Environment Management
*   Run simulations using `uv run simulation_script.py` to ensure the correct environment is used.
*   Add new dependencies with `uv add <package>`.

## 6. Reproducibility & Sharing

*   **Lockfile**: Always commit `uv.lock`. This file guarantees that everyone running the project has the exact same package versions.
*   **One-Click Setup**: Use the provided `run.sh` script to set up the environment and run tests.
*   **Clean Environments**: If you encounter issues, try deleting the `.venv` folder and running `./run.sh` again to rebuild the environment from scratch.

