import sys
import re
from typing import List, Dict
from utils.split_abc import count_beats
from copy import deepcopy

DEBUG=False

def parse_voice_to_staff(score_directive: str) -> Dict[str, int]:
    voice2staff = {}
    staff_cnt = 0
    # Find grouped voices
    for staff_str in re.findall(r'\([^\)]+\)', score_directive):
        staff_cnt += 1
        for voice_str in re.findall(r'\d+', staff_str):
            voice2staff[voice_str] = staff_cnt

    # Find ungrouped voices
    for voice_str in re.findall(r'\d+', score_directive):
        if voice_str not in voice2staff:
            staff_cnt += 1
            voice2staff[voice_str] = staff_cnt

    return voice2staff


def split_single_voice_into_measures(voice_content: str, initial_bpm: int, is_first_system: bool, is_last_system: bool) -> List[str]:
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
    bpm = initial_bpm
    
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
            bpm = 8*int(meter_change.group(1))/int(meter_change.group(2))
        # try:
        #     count_beats(measure)
        # except:
        #     #breakpoint()
        #     raise ValueError(f"Error: measure {measure} is not valid")

        # if bpm:
        #     if count_beats(measure) < bpm - 1e-5:
        #         # Check pickup measure (beggining and ending)
        #         if current_pos != 0 and voice_content[end:].strip() != '':
        #             continue
        #         # if current_pos == 0 and not is_first_system:
        #         #     continue
        #         # if current_pos == len(voice_content) - 1 and not is_last_system:
        #         #     continue
        #         if current_pos == 0:
        #             has_pickup = True
        #     assert count_beats(measure) < bpm + 1e-5, f"Error: measure {measure} has {count_beats(measure)} beats, greater than {bpm}, {voice_content}, {current_pos}"

        measures.append(measure)
        current_pos = end
    
    # Check for remaining content
    if current_pos < len(voice_content):
        remaining = voice_content[current_pos:].strip()
        if remaining and not re.fullmatch(r'\[[KM]:[^\n]+\]', remaining):
            raise ValueError(f"Error: remaining content is not empty: {remaining}\n{voice_content}")
        measures[-1] += remaining
    
    return measures, has_pickup, bpm


def create_dummy_line(voice_content: str, bpm: int, is_first_system: bool, is_last_system: bool, keep_clef_change: bool) -> str:
    if voice_content.endswith('$'):
        voice_content = voice_content[:-1]
    measures, has_pickup, new_bpm = split_single_voice_into_measures(voice_content, bpm, is_first_system, is_last_system)
    dummy_line = ''
    for measure in measures:
        ending = measure.strip().split(' ')[-1]
        segments = re.split(r'(\[[MK]:[^\]]+\])', ' '.join(measure.strip().split(' ')[:-1]))
        prefix = ''
        previous_beats = 0
        for segment in segments:
            prefix += segment
            if re.match(r'\[[MK]:[^\]]+\]', segment):
                if not keep_clef_change and re.match(r'\[K:[^\]]*\]', segment):
                    continue
                dummy_line += segment
            else:
                beats = count_beats(prefix) - previous_beats
                previous_beats = count_beats(prefix)
                if abs(beats) < 1e-5:
                    continue
                if abs(int(beats + 0.5) - beats) > 1e-5: # if beats is not an integer
                    valid_p = None
                    for p in [2, 3, 4]:
                        if abs(beats * p - int(beats * p + 0.5)) < 1e-5:
                            valid_p = p
                            numerator = int(beats * valid_p + 0.5)
                            beats = f"{numerator if numerator != 1 else ''}/{valid_p if valid_p != 2 or numerator != 1 else ''}"
                            break
                    if valid_p is None:
                        raise ValueError(f"Error: non rational beats {beats}")
                else:
                    if int(beats + 0.5) == 1:
                        beats = ''
                    else:
                        beats = f'{int(beats + 0.5)}'
                    
                    
                dummy_line += f' x{beats}'

        if dummy_line != '':
            dummy_line += f' {ending}'
        else:
            dummy_line = ending
    
    return dummy_line, new_bpm


def merge_voice_body(voice_ids: List[str], voice_contents: List[str], initial_bpm: int, voice2staff: Dict[str, int]) -> str:
    staff2voice = {staff_id: [] for staff_id in voice2staff.values()}
    for voice_id in voice_ids:
        staff2voice[voice2staff[voice_id]].append(voice_id)
    
    voice_id_to_content = {voice_id: '' for voice_id in voice_ids}
    cur_voice = None
    cur_bpm = initial_bpm
    for system_idx, system in enumerate(voice_contents):
        system_voice_id_to_content = {}
        dummy_line = None
        for line in system.split('\n'):
            if line.startswith(r'%%'):
                continue
            if line.startswith('V:'):
                voice_id = line.split(' ')[0].split(':')[1].strip()
                cur_voice = voice_id
            elif re.match(r'[KI]:', line):
                continue
            else:
                if cur_voice is None:
                    raise ValueError(f"Error: voice {cur_voice} not found in {system}")
                if cur_voice not in system_voice_id_to_content:
                    system_voice_id_to_content[cur_voice] = ''
                system_voice_id_to_content[cur_voice] += line

        new_bpms = []
        for voice in voice_ids:
            if voice in system_voice_id_to_content:
                voice_id_to_content[voice] += system_voice_id_to_content[voice] + '\n'
            else:
                voices_on_same_staff = staff2voice[voice2staff[voice]]

                voice_on_same_staff = None
                for voice_y in voices_on_same_staff:
                    if voice_y == voice or voice_y not in system_voice_id_to_content:
                        continue
                    voice_on_same_staff = voice_y
                    break
                if voice_on_same_staff is None:
                    dummy_line, new_bpm = create_dummy_line(list(system_voice_id_to_content.values())[0], cur_bpm, system_idx == 0, system_idx == len(voice_contents) - 1, keep_clef_change=False)
                else:
                    dummy_line, new_bpm = create_dummy_line(system_voice_id_to_content[voice_on_same_staff], cur_bpm, system_idx == 0, system_idx == len(voice_contents) - 1, keep_clef_change=True)
                voice_id_to_content[voice] += dummy_line + '$\n'
                new_bpms.append(new_bpm)
        if len(new_bpms) == 0:
            continue
        assert all(new_bpm == new_bpms[0] for new_bpm in new_bpms), f"Error: different bpm in voices {voice_ids}"
        cur_bpm = new_bpms[0]
    
    merged_voice_body = ''
    for voice_id in sorted(voice_ids, key=lambda x: int(x)):
        merged_voice_body += f'V:{voice_id}\n'
        merged_voice_body += voice_id_to_content[voice_id]

    return merged_voice_body


def merge_abc(abc_contents: List[str]) -> str:
    for i in range(len(abc_contents), 1, -1):
        try:
            return merge_abc_by_voice(deepcopy(abc_contents[:i]))
        except:
            pass
    return abc_contents[0]

def concat_abc_by_voice(abc_contents: List[str]) -> str:
    match = re.search(r'V:\d+', abc_contents[0])
    if match is None:
        raise ValueError(f"Error: V: not found in {abc_contents[0]}")
    header = abc_contents[0][:match.start()]
    first_system = abc_contents[0][match.start():]
    abc_contents[0] = first_system
    
    score_directive = ''
    voice_content = {}
    voice_headers = {}
    for abc_system in abc_contents:
        cur_voice_id = '1'
        for line in abc_system.strip().split('\n'):
            if line.startswith(r'%%score'):
                score_directive = line + '\n'
                continue
            if line.startswith('V:'):
                voice_id = line.split(' ')[0].split(':')[1].strip()
                if voice_id not in voice_headers:
                    voice_headers[voice_id] = line + '\n'
                    voice_content[voice_id] = line.split(' ')[0] + '\n'
                cur_voice_id = voice_id
            else:
                voice_content[cur_voice_id] += line + '\n'
    
    m = re.search(r'X:1\n', header)
    if m is not None:
        header = header[:m.start()] + m.group(0).replace('\n', '\n'+score_directive ) + header[m.end():]
    else:
        header = score_directive + header

    return header + ''.join(voice_headers.values()) + ''.join(voice_content.values())
    
def merge_abc_by_voice(abc_contents: List[str]) -> str:
    voice_ids = sorted(list(set(re.findall(r'V:(\d+)', ''.join(abc_contents)))))
    match = re.search(r'V:\d+', abc_contents[0])
    if match is None:
        raise ValueError(f"Error: V: not found in {abc_contents[0]}")
    header = abc_contents[0][:match.start()]
    first_system = abc_contents[0][match.start():]
    abc_contents[0] = first_system

    # Get beats per measure
    beats_per_measure = None
    for header_line in header.split('\n'):
        if header_line.startswith('M:'):
            m = re.match(r'M:(\d+)/(\d+)', header_line)
            if m:
                assert 8*int(m.group(1)) % int(m.group(2)) == 0, f"Error: beats per measure {beats_per_measure} is not an integer"
                beats_per_measure = 8*int(m.group(1))//int(m.group(2))
            else:
                break

    if r"%%score" in ''.join(abc_contents):
        score_directive = re.findall(r'%%score [^\n]+\n', ''.join(abc_contents))[-1]
        last_title = re.search(r"[XTCZ]:[^\n]*\n[^TCZ]?:", header)
        assert last_title is not None, f"Error: last title not found in {header}"
        merged_abc = header[:last_title.start()] + last_title.group(0).replace('\n', '\n'+score_directive) + header[last_title.end():]
        voices_in_directive = re.findall(r'\d+', score_directive)
        voice_ids = sorted(voice_ids, key=lambda x: voices_in_directive.index(x))

        voice2staff = parse_voice_to_staff(score_directive)
    else:
        merged_abc = header
        voice2staff = {'1': 1}
    
    staff2clef = {}
    voice_headers = {}

    # Infer initial voice header for each voice
    ## Retrieve initial voice headers in first system
    for voice_header_lines in re.findall(r'(V:\d+[^\n]*\n)(([KI]:[^\n]*\n)*)', abc_contents[0]):
        voice_header_line = voice_header_lines[0]
        voice_extra_headers = voice_header_lines[1]
        voice_id = voice_header_line.split(' ')[0].split(':')[1].strip()
        voice_headers[voice_id] = voice_header_line + voice_extra_headers
        clef = voice_header_line.split(' ')[1] if len(voice_header_line.split(' ')) > 1 else ''
        if voice2staff[voice_id] in staff2clef and staff2clef[voice2staff[voice_id]] != clef:
            if DEBUG:
                raise ValueError(f"Error: voice {voice_id} has conflicting clefs in {abc_contents[0]}")
            else:
                print(f"Warning: voice {voice_id} has conflicting clefs in {abc_contents[0]}")
                continue
        staff2clef[voice2staff[voice_id]] = clef

    ## Infer missing voice headers in the first system
    for voice_id in voice_ids:
        if voice_id in voice_headers:
            continue

        voice_header_line = re.search(fr'V:{voice_id}[^\n]*\n([KI]:[^\n]*\n)*', ''.join(abc_contents))
        if voice_header_line is None:
            raise ValueError(f"Error: voice {voice_id} not found in {abc_contents[0]}")

        if voice2staff[voice_id] in staff2clef:
            voice_headers_lines = voice_header_line.group(0).split('\n')
            voice_header_info = voice_headers_lines[0].split(' ')
            if len(voice_header_info) == 1:
                voice_header_info.append(staff2clef[voice2staff[voice_id]])
            else:
                voice_header_info[1] = staff2clef[voice2staff[voice_id]]
            voice_headers[voice_id] = '\n'.join([' '.join(voice_header_info), *voice_headers_lines[1:]])
        else:
            voice_headers[voice_id] = voice_header_line.group(0)
    
    for voice_id in voice_ids:
        merged_abc += voice_headers[voice_id]


    # Merge voice content
    merged_abc += merge_voice_body(voice_ids, abc_contents, beats_per_measure, voice2staff)

    return merged_abc


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python merge_abc.py <abc_file>")
        print("Example: python merge_abc.py test.abc")
        sys.exit(1)
    
    abc_file = sys.argv[1]

    with open(abc_file, 'r', encoding='utf-8') as f:
        abc_content = f.read()

    if r"%%score" not in abc_content:
        abc_contents = []
        for idx, line in enumerate(abc_content.split("$\nV:1")):
            if idx != 0:
                line = "V:1" + line
            if not line.endswith("\n"):
                line = line + "$\n"
            abc_contents.append(line)
    
    else:
        abc_contents = re.findall(r'.*?%%score [^\n]+\n', abc_content, re.DOTALL)

    abc_content = merge_abc(abc_contents)
    print(abc_content)
