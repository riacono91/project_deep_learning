"""
This is the initialization header code file for the complete covid19 xray recognition project.
file is essential for making the src directory a Python package. Its primary purpose is to tell Python that this directory
should be treated as a module, allowing you to import code from its subdirectories (like src.features or src.models).

it is feasible to run code inside __init__.py that sets up configuration or initializes variables for the ENTIRE package when it is imported.

with this file it also can be controlled, what is exposed to the outside world. 
You can use the __all__ variable to specify which modules or functions should be imported when a user runs:
     from src import *
This helps prevent accidental imports and keeps the namespace clean. 

Project team:  Rita, Nizar, Stephen
project kick off: 2025-08-11
verion: 2025-08-18_1

"""