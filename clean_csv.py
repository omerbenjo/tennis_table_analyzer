#!/usr/bin/env python3
"""
Clean player_positions.csv by filtering out close-ups and replays.
Uses heuristics based on player separation and position bounds.
"""
import pandas as pd
import numpy as np
import sys

def clean_csv(input_csv, output_csv, frame_width=1920, frame_height=1080):
    df = pd.read_csv(input_csv)
    
    # Keep only rows where both players have valid coordinates
    valid_rows = df.dropna(subset=['player1_x', 'player1_y', 'player2_x', 'player2_y'])
    
    # Calculate X distance between players for each row
    valid_rows['x_distance'] = abs(valid_rows['player1_x'] - valid_rows['player2_x'])
    
    # Minimum X distance threshold (25% of frame width)
    min_x_distance = 0.25 * frame_width
    
    # Additionally filter: players should not be too close to edges simultaneously
    # (close-ups often have one player at extreme edge)
    margin = 0.05 * frame_width  # 5% margin
    valid_rows['p1_near_edge'] = (valid_rows['player1_x'] < margin) | (valid_rows['player1_x'] > frame_width - margin)
    valid_rows['p2_near_edge'] = (valid_rows['player2_x'] < margin) | (valid_rows['player2_x'] > frame_width - margin)
    # Both players near opposite edges is actually valid (they're at sides of table)
    # Reject if both are near the SAME edge (both on left or both on right) - indicates close-up
    valid_rows['both_left'] = (valid_rows['player1_x'] < frame_width * 0.3) & (valid_rows['player2_x'] < frame_width * 0.3)
    valid_rows['both_right'] = (valid_rows['player1_x'] > frame_width * 0.7) & (valid_rows['player2_x'] > frame_width * 0.7)
    
    # Apply filters
    cleaned = valid_rows[
        (valid_rows['x_distance'] >= min_x_distance) &
        ~(valid_rows['both_left']) &
        ~(valid_rows['both_right'])
    ].copy()
    
    # Drop helper columns
    cleaned = cleaned.drop(columns=['x_distance', 'p1_near_edge', 'p2_near_edge', 'both_left', 'both_right'])
    
    # Sort by frame number
    cleaned = cleaned.sort_values('frame')
    
    print(f"Original frames: {len(df)}")
    print(f"Valid gameplay frames: {len(cleaned)}")
    print(f"Filtered out: {len(df) - len(cleaned)} frames (close-ups/replays)")
    
    # Save cleaned CSV
    cleaned.to_csv(output_csv, index=False)
    print(f"Cleaned CSV saved to: {output_csv}")

if __name__ == "__main__":
    input_csv = "player_positions.csv"
    output_csv = "player_positions_cleaned.csv"
    clean_csv(input_csv, output_csv)
