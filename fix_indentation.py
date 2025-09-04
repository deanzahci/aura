#!/usr/bin/env python3
"""
Script to find and fix all indentation errors caused by commented out print/logging statements
"""
import re

def fix_empty_blocks():
    with open('app/main.py', 'r') as f:
        lines = f.readlines()
    
    modified = False
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        
        # Check if this is a control structure line that ends with :
        if re.match(r'^\s*(if|else|elif|try|except|finally|for|while|with|def|class).*:\s*$', stripped):
            # Look ahead to see if the next block only contains commented lines
            indent_level = len(line) - len(line.lstrip())
            j = i + 1
            has_executable_code = False
            
            # Check the indented block that follows
            while j < len(lines):
                next_line = lines[j]
                next_stripped = next_line.strip()
                next_indent = len(next_line) - len(next_line.lstrip())
                
                # If we've dedented or reached end, stop checking
                if next_stripped and next_indent <= indent_level:
                    break
                
                # If this line has executable code (not just comments or empty)
                if next_stripped and not next_stripped.startswith('#'):
                    has_executable_code = True
                    break
                    
                j += 1
            
            # If no executable code found in the block, add 'pass'
            if not has_executable_code and j > i + 1:
                # Insert 'pass' right after the control structure
                pass_line = ' ' * (indent_level + 4) + 'pass\n'
                lines.insert(i + 1, pass_line)
                modified = True
                print(f"Added 'pass' after line {i + 1}: {stripped}")
        
        i += 1
    
    if modified:
        with open('app/main.py', 'w') as f:
            f.writelines(lines)
        print("✅ Fixed empty blocks")
    else:
        print("✅ No empty blocks found")

if __name__ == "__main__":
    fix_empty_blocks()
