import os
from typing import Dict, List, Tuple, Union

import librosa
import numpy as np
from guitarpro import PitchClass
from scipy.io import wavfile

# The provided “samples” folder contains a bunch of audio wave files.
# Each file is a short recording of an instrument playing a single note.
# The file “music_data.txt” contains data for the first two bars of Bach’s first invention (without the mordents).
# However, as you will see, this music data file has one or more mistakes, which you must fix.

# Write a program that loads the audio samples (using a library to read wave files,
# like scipy.io) and the music data file, and then renders the resulting piece as
# an output file called “output.wav”.

# Provide comments in the code to explain your approach and what your code does.
# In addition, describe what problem(s) you found in the music data file.


# sample rate of audio files
sr = 44100

# samples directory
SAMPLES_DIR = "samples"

# music data file
DATA_FILE = "music_data.txt"

# TODO: replace this line with code according to the assignment.
# references:
# sheet: https://www.mutopiaproject.org/ftp/BachJS/BWV772/bach-invention-01/bach-invention-01-a4.pdf
# note number: https://inspiredacoustics.com/en/MIDI_note_numbers_and_center_frequencies

FIXED_DATA = "fixed_music_data.txt"
task_folder = os.path.dirname(os.path.abspath(__name__))
data_path = os.path.join(task_folder, FIXED_DATA)
sample_folder = os.path.join(task_folder, SAMPLES_DIR)


def read_music_data(file_path: str) -> Tuple[int, Dict[str, List[Tuple[str, str]]]]:
    """
    Load information from the music data txt file

    :param file_path: Path to music data txt
    :return: The tempo of music (bpm) and tracks (order of each and its duration in a list)
    """
    with open(file_path, "r") as f:
        lines = f.readlines()

    # remove \n and empty rows
    data_entry = [l.strip() for l in lines if l.strip() != ""]

    tracks = {}
    tempo = 120  # default tempo
    current_track = None
    current_dur = None
    track_notes = []
    for entry in data_entry:
        # read tempo row
        if entry.startswith("tempo"):
            tempo = int(entry.split("tempo")[-1].strip())
        # read bars
        else:
            # new track of instrument
            if entry.islower():
                if current_track is not None:
                    tracks[current_track] = track_notes
                current_track = entry
                track_notes = []
            else:
                elements = entry.split()
                for e in elements:
                    if len(e) == 1 and e != "R":
                        current_dur = e
                    else:
                        track_notes.append((e, current_dur))
    tracks[current_track] = track_notes
    return tempo, tracks


def note_to_number(note: str) -> int:
    """
    Based on https://github.com/dada-bots/dadaGP/blob/dc0f2030ec5802dca0ad8b17c3ab97514e69bc08/dadagp.py#L190-L195
    Convert note symbol to midi note number. from Sarmento et al., 2021

    :param note: Note symbol string (e.g., C3, E4)
    :return: MIDI note number
    """
    octave = int(note[-1:])
    pitch_class = note[:-1]
    pitch_value = PitchClass(pitch_class).value

    return 12 + octave * 12 + pitch_value


def load_samples(
    sample_folder: str, tracks: Dict[str, List[Tuple[str, str]]]
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Load the sample audio wav files

    :param sample_folder: folder where sample wav files locate
    :param tracks: Each instrument and its notes needed, format: {<instrument>: [(<note>, <duration>)),...],...}
    :return: Each instrument's loaded note audio sample:  {<instrument>: {<note>: <wav>}}
    """
    result = {}
    for instrument, contents in tracks.items():
        # store each note and corresponding loaded array of one instrument
        samples = {}

        # get all needed notes except for Rest
        notes = {note for note, dur in contents if note != "R"}
        for n in notes:
            note_num = note_to_number(n)
            # get path based on file name format
            sample_path = os.path.join(sample_folder, f"{instrument}_{note_num}.wav")
            _, wf = wavfile.read(sample_path)
            samples[n] = wf
        result[instrument] = samples

    return result


def note_waveform(
    sample_wf: np.ndarray,
    note_dur: str,
    tempo: int,
    uni_beat: str = "Q",
):
    """
    Adjust wav array of one note based on note duration

    :param sample_wf: array loaded from audio samples
    :param note_dur: the symbol of note duration, e.g., H: half, Q: quarter
    :param tempo: beats per minute
    :param uni_beat: beat unit from time signature, default is quarter note
    :return: the wave array with adjusted length
    """
    # each notation and its corresponding beat duration
    dur_beats = {"H": 0.5, "Q": 0.25, "E": 0.125, "S": 0.0625}

    wf_len = sample_wf.shape[0]
    # note duration in seconds
    note_seconds = (60.0 / tempo) / (dur_beats[uni_beat] / dur_beats[note_dur])

    # adjust original sample wave
    out_rate = wf_len / (note_seconds * sr)
    out_wf = librosa.effects.time_stretch(sample_wf, rate=out_rate)
    return out_wf


def build_track(
    notes: List[Tuple[str, str]],
    waveforms: Dict[str, np.ndarray],
    tempo: int,
) -> np.ndarray:
    """
    Build the track waveform of one instrument

    :param notes: list of (<note>, <duration>)
    :param waveforms: Instrument's loaded audio wave for each note {<note>: <wav array>}
    :param tempo: beat per minute of the music
    :return: the array of music wave based on input notes
    """
    # store each note's wave at different duration
    notes_samples = {}

    waves = []
    for n, d in notes:
        try:
            wf = notes_samples[n][d]
        # adjust original sample for the note at a specific duration
        except KeyError:
            sample_wf = waveforms[n]
            wf = note_waveform(sample_wf, d, tempo)
            try:
                notes_samples[n][d] = wf
            except KeyError:
                notes_samples[n] = {d: wf}
        waves.append(wf)

    return np.concatenate(waves, axis=0)


def main():
    """
    Errors identified in the music data file:
    1. Line 6, 3rd measure of the clarinet: it is supposed to be E4 instead of B4
    2. Line 10, 2nd measure of the bass: the E3 is supposed to be a E indicating eighth note

    Difference from the reference sheet but still kept:
    Neither instrument's first note in the third measure is quarter (clarinet: sixteenth; bass: eighth),
    but that is kept since notes are correct

    """
    task_folder = os.path.dirname(os.path.abspath(__name__))

    # new data file with errors fixed
    data_path = os.path.join(task_folder, f"fixed_{DATA_FILE}")

    # read data file
    tempo, tracks = read_music_data(data_path)

    # load sample files needed:
    sample_folder = os.path.join(task_folder, SAMPLES_DIR)
    loaded_waves = load_samples(sample_folder, tracks)

    # add rest note as zeros
    for instrument in loaded_waves.keys():
        loaded_waves[instrument]["R"] = np.zeros(sr * 2)

    # build each instrument's track based on music data
    output_waves = []
    for instrument, notes in tracks.items():
        instrument_wfs = loaded_waves[instrument]
        wf = build_track(notes, instrument_wfs, tempo)
        output_waves.append(wf)

    # mix the output and write to file
    output = np.sum(np.stack(output_waves, axis=0), axis=0)
    output_path = os.path.join(task_folder, "output.wav")
    wavfile.write(output_path, sr, output)
    print(f"Output file written to `{output_path}`")


if __name__ == "__main__":
    main()
