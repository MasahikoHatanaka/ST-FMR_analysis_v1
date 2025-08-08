import re
from typing import Dict, Union

def parse_layer_structure(folder_name: str) -> Dict[str, Union[float, str]]:
    """
    Parses a folder name containing layer structure information and extracts thickness values.
    
    Args:
        folder_name (str): Folder name in format 'sample_Material1(thickness1)_Material2(thickness2)_...'
                          Example: 'sample_Ti(10)_Pt(2)_Co(t)'
    
    Returns:
        Dict[str, Union[float, str]]: Dictionary with keys 't_Material' and values as float or 't'
                                     Example: {'t_Ti': 10.0, 't_Pt': 2.0, 't_Co': 't'}
    
    Raises:
        ValueError: If folder name format is invalid or cannot be parsed
    """
    # Remove 'sample_' prefix if present
    if folder_name.startswith('sample_'):
        folder_name = folder_name[7:]
    
    # Regular expression pattern to match Material(thickness) pairs
    pattern = r'([A-Za-z]+)\(([^)]+)\)'
    matches = re.findall(pattern, folder_name)
    
    if not matches:
        raise ValueError(f"No valid material-thickness pairs found in: {folder_name}")
    
    result = {}
    for material, thickness in matches:
        key = f't_{material}'
        # Convert thickness to float if it's a number, keep as 't' if it's 't'
        value = thickness if thickness == 't' else float(thickness)
        result[key] = value
    
    return result


# Test function
if __name__ == "__main__":
    test_names = [
        'sample_Ti(10)_Pt(2)_Co(t)',
        'Ti(10)_Pt(2)_Co(t)',
        'sample_Ti(5)_Cu(3)_Fe(t)',
    ]
    
    for name in test_names:
        try:
            result = parse_layer_structure(name)
            print(f"Input: {name}")
            print(f"Result: {result}\n")
        except ValueError as e:
            print(f"Error parsing {name}: {str(e)}\n")
