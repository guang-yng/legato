#!/usr/bin/env python3
"""
ABC File Splitter

This script takes an ABC file and a list of measure counts per line,
then splits the ABC content into lines based on those counts.
"""

import re
from math import ceil, floor
import sys
from typing import List, Dict, Tuple

# Mapping of closing parentheses to opening ones
PARENTHESES_MAP = {')': '(', ']': '[', '}': '{', '@': '@'}

def split_unquoted_dollar(s):
    i = 0
    in_quotes = False
    result = ['']
    while i < len(s):
        if s[i] == '\\':
            i += 1
        elif s[i] == '$' and not in_quotes:
            result.append('')
        else:
            result[-1] += s[i]
            if s[i] == '"':
                in_quotes = not in_quotes
        i += 1
    return result

def is_empty_line(line: str) -> bool:
    """
    Check if a tune body contains notes, rests, decorations or other musical elements.
    
    Args:
        line: The line to check
        
    Returns:
        True if the line contains no musical elements, False otherwise
    """
    if not line:
        return True
    
    # Remove key signature & other directives
    line_without_keys = re.sub(r'\[[MKQ]:[^\]]*\]', '', line)
    
    # Check if line has any musical elements (notes, rests, decorations)
    has_musical_elements = bool(re.search(r'[a-gA-Gz"!]', line_without_keys))
    
    # Check if line only contains formatting characters
    has_only_formatting = bool(re.fullmatch(r'([x\[\]\-/<>:|%\d\n,^()\._STP\{\} ])+', line_without_keys))
    
    return not has_musical_elements and has_only_formatting

def update_score_directive(score_directive: str, voice_headers: Dict[int, str]) -> str:
    """
    Update the score directive by removing voices that have empty content.
    
    Args:
        score_directive: The original score directive
        voice_headers: Dictionary mapping voice IDs to their headers
        
    Returns:
        Updated score directive with empty voices removed
    """
    voice_ids_to_remove = set(str(voice_id) for voice_id in voice_headers.keys())
    stack = ['@']
    
    for token in score_directive.split(' ') + ['@']:
        if token not in [')', ']', '}', '@']:
            stack.append(token)
            continue
            
        # Process closing parenthesis
        process_stack = []
        while stack and stack[-1] != PARENTHESES_MAP[token]:
            process_stack.append(stack.pop())
        
        if not stack:
            raise ValueError(f"Error: in score directive '{score_directive}' no opening parenthesis for '{token}'")
        stack.pop()
        
        # Filter out voices to remove
        filtered_content = []
        while process_stack:
            unit = process_stack.pop()
            if unit in voice_ids_to_remove:
                # Remove trailing separators
                while filtered_content and filtered_content[-1] == '|':
                    filtered_content.pop()
                continue
            filtered_content.append(unit)
        
        # Reconstruct the group
        if (len(filtered_content) <= 1 and token == ')') or token == '@':
            stack.append(' '.join(filtered_content))
        else:
            stack.append(' '.join([PARENTHESES_MAP[token], *filtered_content, token]))
    
    result = ' '.join(stack)
    remaining_voices = set(result.split(' '))
    
    # Verify all specified voices were removed
    for voice_id in voice_headers:
        if str(voice_id) in remaining_voices:
            raise ValueError(f"Error: empty staff in score directive '{score_directive}' when removing {voice_headers.keys()}, result {result}")
    
    return result

def remove_unquoted_dollar_signs(text: str) -> str:
    """
    Remove unquoted dollar signs from text.
    
    Args:
        text: The text to process
        
    Returns:
        Text with unquoted dollar signs removed
    """
    result = ''
    in_quotes = False
    i = 0
    
    while i < len(text):
        char = text[i]
        
        if char == '$' and not in_quotes:
            # Skip unquoted dollar sign
            pass
        else:
            result += char
            if char == '\\':
                # Handle escaped characters
                result += text[i + 1]
                i += 1
            elif char == '"':
                in_quotes = not in_quotes
        i += 1
    
    return result

def parse_abc_content(abc_content: str) -> Tuple[List[str], Dict[int, str], Dict[int, str]]:
    """
    Parse ABC content into headers, voice headers, and voice content.
    
    Args:
        abc_content: The ABC file content
        
    Returns:
        Tuple of (headers, voice_headers, voice_content)
    """
    # Remove voice arrangement directive temporarily
    voice_arrangement_match = re.search(r'%%score ([^\n]+)\n', abc_content)
    if voice_arrangement_match:
        abc_content = abc_content[:voice_arrangement_match.start()] + abc_content[voice_arrangement_match.end():]
    
    # Remove measure numbers
    abc_content = re.sub(r'\s?%\d+\n', '\n', abc_content)
    
    # Split into lines, excluding lyrics
    lines = [line for line in abc_content.split('\n') if not line.startswith('w:')]
    
    if not lines or lines[-1] != '':
        raise ValueError("Error: last line in ABC is not empty")
    
    lines = lines[:-1]  # Remove the last empty line
    
    headers = []
    voice_headers = {}
    voice_content = {}
    active_voice = None
    
    in_header = True
    for line in lines:
        if line.startswith('V:'):
            in_header = False
            voice_id = int(line.split(' ')[0].split(':')[1].strip())
            if voice_id not in voice_headers:
                voice_headers[voice_id] = line
            else:
                voice_content[voice_id] = ''
            active_voice = voice_id
        elif in_header:
            # If no active voice, it's a header
            headers.append(line)
        else:
            # If there is an active voice, append to that voice's content
            if active_voice not in voice_content:
                voice_headers[active_voice] += '\n' + line
            else:
                voice_content[active_voice] += line
    
    if voice_headers.keys() != voice_content.keys():
        raise ValueError("Error: some voices defined but not used")
    
    if len(voice_headers) > 20:
        raise ValueError(f"Error: too many voices ({len(voice_headers)})")
    
    return headers, voice_headers, voice_content, voice_arrangement_match

def count_beats(measure: str) -> int:
    # Remove double quoted content and content surrounded by !
    measure_stripped = re.sub(r'"[^"]*"|![^!]*!|\{[^\}]*\}|\[[MKQI]:[^\]]*\]|[,\'^_=-]', '', measure)
    note_pattern = r'([A-Ga-gzx]|\[[A-Ga-g]+\])([\/\d]+)?([<>])?'    
    tuplet_pattern = r'(\(\d+(:\d+(:\d+)?)?)'
    beats = 0
    multiplier = 1
    multiplier2 = 1
    to_apply = 0
    for match in re.finditer(note_pattern + '|' + tuplet_pattern, measure_stripped):
        if match.group(1) is None:
            assert to_apply == 0, f"Error: to_apply is not 0 when starting a tuplet"
            p = int(match.group(4).split(':')[0][1:])
            if match.group(5) is None:
                if p == 2:
                    multiplier = 3/2
                elif p == 3:
                    multiplier = 2/3
                elif p == 4:
                    multiplier = 3/4
                else:
                    raise ValueError(f"Error: tuplet {match.group(0)} is not supported")
                r = p
            else:
                if match.group(6) is None:
                    q = int(match.group(5)[1:])
                    r = p
                else:
                    q = int(match.group(5).split(':')[1])
                    r = int(match.group(6)[1:])
                multiplier = q/p
            to_apply = r
        else:
            try:
                if match.group(2) and '/' in match.group(2):
                    a, b = match.group(2).split('/')
                    a = int(a) if a != '' else 1
                    b = int(b) if b != '' else 2
                    duration = a/b
                else:
                    duration = int(match.group(2)) if match.group(2) else 1
                duration *= multiplier2
                multiplier2 = 1
                if match.group(3):
                    if match.group(3) == '>':
                        duration *= 1.5
                        multiplier2 = 0.5
                    elif match.group(3) == '<':
                        duration *= 0.5
                        multiplier2 = 1.5
            except:
                raise ValueError(f"Error: duration {match.group(2)} is not a number")
            if to_apply > 0:
                beats += multiplier * duration
                to_apply -= 1
            else:
                beats += duration
    return beats

def split_voice_into_measures(voice_content: str, beats_per_measure: int) -> List[str]:
    """
    Split voice content into a list of measures.
    Each measure ends with measure boundaries (included).
    
    Args:
        voice_content: The voice content as a string
        
    Returns:
        List of measures as strings
    """
    measures = []
    current_pos = 0
    has_pickup = False
    
    # Pattern to match all measure boundaries
    boundary_pattern = r'(\|\||::|:\||\|:|\|\]|\|)([1234](,[1234])*)?'
    
    # Find all matches
    matches = [(match.start(), match.end(), match.group()) 
               for match in re.finditer(boundary_pattern, voice_content)]
    
    # Split into measures
    for start, end, boundary in matches:
        if current_pos > start:
            raise ValueError(f"Error: measure boundary at {start} is before current position {current_pos}")
        
        measure = voice_content[current_pos:end]
        meter_change = re.search(r'\[M:(\d+)/(\d+)\]', measure)
        if meter_change:
            beats_per_measure = 8*int(meter_change.group(1))/int(meter_change.group(2))
        try:
            count_beats(measure)
        except:
            #breakpoint()
            raise ValueError(f"Error: measure {measure} is not valid")

        if beats_per_measure:
            if count_beats(measure) < beats_per_measure - 1e-5:
                # Check pickup measure (beggining and ending)
                if current_pos != 0 and voice_content[end:].strip() != '':
                    continue
                if current_pos == 0:
                    has_pickup = True
            assert count_beats(measure) < beats_per_measure + 1e-5, f"Error: measure {measure} has {count_beats(measure)} beats, greater than {beats_per_measure}"

        measures.append(measure)
        current_pos = end
    
    # Check for remaining content
    if current_pos < len(voice_content):
        remaining = voice_content[current_pos:].strip()
        if remaining:
            raise ValueError(f"Error: remaining content is not empty: {remaining}")
    
    return measures, has_pickup

def split_measure(measure: str) -> Tuple[str, str]:
    """
    Split a measure into two parts.
    """
    splitter = r'::|:\|[1234](,[1234])?|\[[KM]:[^\]]*\]'
    assert len(re.findall(splitter, measure)) == 1, f"Error: unable to split measure {measure}"
    match = re.search(splitter, measure)
    return measure[:match.end()], measure[match.end():]

def megre_splitted_voices(headers, voice_headers, voice_content, num_lines, voice_arrangement_match):
    abc_lines = []
    
    # Generate output lines
    for line_idx in range(num_lines):
        # Add headers only to the first line
        if line_idx == 0:
            abc_lines.append('\n'.join(headers) + '\n')
        else:
            abc_lines.append("")
        
        for voice_id in voice_content:
            line_content = voice_content[voice_id][line_idx]
            
            if is_empty_line(line_content):
                # Handle clef changes in empty lines
                clef_changes = re.findall(r'\[K:((treble|bass|tenor|alto|perc)(([+-](8|15))|\d)?)\]', line_content)
                if clef_changes and voice_id in voice_headers:
                    voice_header_lines = voice_headers[voice_id].split('\n')
                    entries = voice_header_lines[0].split(' ')
                    if len(entries) == 1:
                        entries.append(clef_changes[-1][0])
                    else:
                        entries[1] = clef_changes[-1][0]
                    voice_headers[voice_id] = ' '.join(entries)
                    if len(voice_header_lines) > 1:
                        voice_headers[voice_id] += '\n' + '\n'.join(voice_header_lines[1:])
                continue
            
            # Add voice header if needed
            if voice_id in voice_headers:
                abc_lines[line_idx] += f"{voice_headers[voice_id]}\n"
                voice_headers.pop(voice_id)
            else:
                abc_lines[line_idx] += f"V:{voice_id}\n"
            
            # Clean up the line content
            line_content = re.sub(r' %\d+\n', '', line_content)
            abc_lines[line_idx] += line_content
            
            # Add line continuation marker
            if line_idx != num_lines - 1:
                abc_lines[line_idx] += '$\n'
            else:
                abc_lines[line_idx] += '\n'
        
        # Add score directive if present
        if voice_arrangement_match:
            score_directive = update_score_directive(voice_arrangement_match.group(1), voice_headers)
            abc_lines[line_idx] += f'%%score {score_directive}\n'
    
    return abc_lines


def split_by_measures_in_abc(abc_content: str, measure_counts: List[int]) -> List[str]:
    """
    Split ABC content into lines based on measure counts.
    
    Args:
        abc_content: The content of the ABC file as a string
        measure_counts: List of measures per line
        
    Returns:
        List of ABC content split into lines
    """
    # Parse ABC content
    headers, voice_headers, voice_content, voice_arrangement_match = parse_abc_content(abc_content)

    # Remove unquoted dollar signs from voice content
    voice_content = {
        voice_id: remove_unquoted_dollar_signs(content) 
        for voice_id, content in voice_content.items()
    }
    
    # Get beats per measure
    beats_per_measure = None
    for header in headers:
        if header.startswith('M:'):
            m = re.match(r'M:(\d+)/(\d+)', header)
            if m:
                assert 8*int(m.group(1)) % int(m.group(2)) == 0, f"Error: beats per measure {beats_per_measure} is not an integer"
                beats_per_measure = 8*int(m.group(1))//int(m.group(2))
            break

    # Split each voice into measures
    voice_measures = {}
    has_pickup = None
    for voice_id, content in voice_content.items():
        voice_measures[voice_id], _has_pickup = split_voice_into_measures(content, beats_per_measure)
        if has_pickup is None:
            has_pickup = _has_pickup
        else:
            assert has_pickup == _has_pickup, f"Error: different pickup measures in voices {voice_id}"
    
    # Verify all voices have the same number of measures
    measure_counts_per_voice = set(len(measures) for measures in voice_measures.values())
    if len(measure_counts_per_voice) != 1:
        raise ValueError(f"Error: different number of measures in voices {[len(measures) for measures in voice_measures.values()]}")
    
    # Concatenate measures according to measure_counts
    for voice_id in voice_content:
        concatenated_measures = []
        current_pos = 0

        _measure_counts = measure_counts.copy()
        if has_pickup:
            _measure_counts[0] += 1
        
        # assert sum(_measure_counts) == len(voice_measures[voice_id]), f"Error: measure counts do not match. Measure counts: {_measure_counts}, voice measures: {voice_measures[voice_id]}"

        for i, measure_count in enumerate(_measure_counts):
            measure_group = []
            left_pos = current_pos
            right_pos = current_pos + measure_count
            if abs(left_pos - floor(left_pos+0.5)) > 1e-5:
                measure_group.append(split_measure(voice_measures[voice_id][floor(left_pos)])[1])

            measure_group += voice_measures[voice_id][ceil(left_pos):floor(right_pos)]

            if abs(right_pos - floor(right_pos+0.5)) > 1e-5:
                measure_content = voice_measures[voice_id][floor(right_pos)]
                if re.match(r'.*:\|[1234](,[1234])*$', measure_content) and re.match(r'.*\|[1234](,[1234])*$', measure_group[-1]):
                    voice_measures[voice_id][floor(right_pos)] += voice_measures[voice_id][floor(right_pos)+1]
                    voice_measures[voice_id].pop(floor(right_pos)+1)
                measure_group.append(split_measure(voice_measures[voice_id][floor(right_pos)])[0])

            concatenated_measures.append(''.join(measure_group))

            current_pos += measure_count

        if current_pos != len(voice_measures[voice_id]):
            # breakpoint()
            raise ValueError(f"Error: measure counts do not match. Measure counts: {_measure_counts}, voice measures: {voice_measures[voice_id]}")
        
        voice_content[voice_id] = concatenated_measures
    
    return megre_splitted_voices(headers, voice_headers, voice_content, len(measure_counts), voice_arrangement_match)


def split_by_linebreak_in_abc(abc_content: str) -> List[str]:
    # Parse ABC content
    headers, voice_headers, voice_content, voice_arrangement_match = parse_abc_content(abc_content)
    for voice_id in voice_content:
        voice_content[voice_id] = split_unquoted_dollar(voice_content[voice_id])

    lengths = [len(voice_content[voice_id]) for voice_id in voice_content]
    assert all(length == lengths[0] for length in lengths), f"Error: some voices have different number of lines {abc_content}"

    return megre_splitted_voices(headers, voice_headers, voice_content, lengths[0], voice_arrangement_match)



def main():
    """Main function to run the ABC splitter."""
    if len(sys.argv) < 3:
        print("Usage: python split_abc.py <abc_file> <measure_counts>")
        print("Example: python split_abc.py test.abc \"7 5 4 4 4 5 4 4 7\"")
        sys.exit(1)
    
    abc_file = sys.argv[1]
    measure_counts_str = sys.argv[2]
    
    try:
        # Parse measure counts
        measure_counts = [int(x.strip()) if '.' not in x else float(x.strip()) for x in measure_counts_str.split()]
    except ValueError:
        print("Error: Invalid measure counts format. Use space-separated integers.")
        sys.exit(1)
    
    try:
        # Read ABC file
        with open(abc_file, 'r', encoding='utf-8') as f:
            abc_content = f.read()
    except FileNotFoundError:
        print(f"Error: File '{abc_file}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)
    
    # Split ABC content
    try:
        split_lines = split_by_measures_in_abc(abc_content, measure_counts)
        
        print(f"\nSuccessfully split into {len(split_lines)} lines:")
        for i, line_content in enumerate(split_lines, 1):
            print(f"\n--- Line {i} ({measure_counts[i-1]} measures) ---")
            print(line_content)
            
    except Exception as e:
        print(f"Error splitting ABC content: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
