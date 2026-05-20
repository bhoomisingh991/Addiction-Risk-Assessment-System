# data_generator.py - CORRECTED VERSION
import numpy as np
import pandas as pd

# ------------------- Alcohol Use Disorder Dataset -------------------
def generate_alcohol_data(n_samples=5000, random_state=42):
    """
    Predict Alcohol Use Disorder risk based on drinking patterns and consequences
    """
    np.random.seed(random_state)
    
    # Drinking frequency (days per week) - probabilities sum to 1
    drinking_frequency = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7], n_samples, 
                                          p=[0.15, 0.12, 0.12, 0.13, 0.13, 0.12, 0.12, 0.11])
    
    # Standard drinks per occasion
    drinks_per_occasion = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n_samples,
                                           p=[0.12, 0.13, 0.13, 0.12, 0.11, 0.10, 0.08, 0.07, 0.07, 0.07])
    
    # Binge drinking episodes (past month)
    binge_episodes = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n_samples,
                                      p=[0.25, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.02])
    
    # Cravings intensity (1-10)
    cravings = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n_samples,
                               p=[0.10, 0.10, 0.10, 0.12, 0.12, 0.11, 0.10, 0.09, 0.08, 0.08])
    
    # Failed attempts to cut down
    failed_attempts = np.random.choice([0, 1, 2, 3, 4, 5], n_samples,
                                       p=[0.40, 0.25, 0.15, 0.10, 0.05, 0.05])
    
    # Neglected responsibilities
    neglected_responsibilities = np.random.binomial(1, 0.25, n_samples)
    
    # Continued use despite problems
    continued_use = np.random.binomial(1, 0.20, n_samples)
    
    # Tolerance (need more for same effect)
    tolerance = np.random.binomial(1, 0.35, n_samples)
    
    # Withdrawal symptoms
    withdrawal = np.random.binomial(1, 0.20, n_samples)
    
    # Time spent obtaining/using/recovering (1-5 scale)
    time_spent = np.random.choice([1, 2, 3, 4, 5], n_samples,
                                 p=[0.30, 0.25, 0.20, 0.15, 0.10])
    
    # Age
    age = np.random.normal(35, 12, n_samples)
    age = np.clip(age, 18, 80)
    
    # Gender (0=F, 1=M)
    gender = np.random.choice([0, 1], n_samples, p=[0.48, 0.52])
    
    # Family history
    family_history = np.random.binomial(1, 0.25, n_samples)
    
    # Target: Alcohol Use Disorder (based on DSM-5 criteria - 2+ criteria = mild, 4+ = moderate/severe)
    aud_criteria_count = (
        (drinking_frequency >= 4).astype(int) +
        (drinks_per_occasion >= 5).astype(int) +
        (binge_episodes >= 2).astype(int) +
        (cravings >= 7).astype(int) +
        (failed_attempts >= 1).astype(int) +
        neglected_responsibilities +
        continued_use +
        tolerance +
        withdrawal +
        (time_spent >= 4).astype(int)
    )
    
    alcohol_disorder = (aud_criteria_count >= 2).astype(int)
    
    # Add noise (flip 5% of labels)
    noise_idx = np.random.choice(n_samples, size=int(0.05*n_samples), replace=False)
    alcohol_disorder[noise_idx] = 1 - alcohol_disorder[noise_idx]
    
    df = pd.DataFrame({
        'drinking_frequency': drinking_frequency,
        'drinks_per_occasion': drinks_per_occasion,
        'binge_episodes': binge_episodes,
        'cravings': cravings,
        'failed_attempts': failed_attempts,
        'neglected_responsibilities': neglected_responsibilities,
        'continued_use': continued_use,
        'tolerance': tolerance,
        'withdrawal': withdrawal,
        'time_spent': time_spent,
        'age': age,
        'gender': gender,
        'family_history': family_history,
        'alcohol_disorder': alcohol_disorder
    })
    return df

# ------------------- Nicotine Dependence Dataset -------------------
def generate_nicotine_data(n_samples=5000, random_state=42):
    """
    Predict Nicotine Dependence risk using Fagerström Test criteria
    """
    np.random.seed(random_state)
    
    # Cigarettes per day
    cigs_per_day = np.random.choice([1, 2, 5, 10, 15, 20, 25, 30, 40, 50], n_samples,
                                   p=[0.06, 0.06, 0.10, 0.14, 0.18, 0.18, 0.10, 0.07, 0.06, 0.05])
    
    # Time to first cigarette after waking (minutes)
    time_to_first = np.random.choice([5, 15, 30, 60, 120], n_samples,
                                    p=[0.28, 0.27, 0.20, 0.15, 0.10])
    
    # Difficulty refraining in no-smoking areas (1-5)
    difficulty_refraining = np.random.choice([1, 2, 3, 4, 5], n_samples,
                                            p=[0.10, 0.15, 0.20, 0.28, 0.27])
    
    # Which cigarette is hardest to give up (1=morning, 2=any, 3=evening)
    hardest_cigarette = np.random.choice([1, 2, 3], n_samples, p=[0.20, 0.50, 0.30])
    
    # Smoke when sick
    smoke_when_sick = np.random.binomial(1, 0.40, n_samples)
    
    # Years smoking
    years_smoking = np.random.normal(15, 10, n_samples)
    years_smoking = np.clip(years_smoking, 0, 60)
    
    # Previous quit attempts
    quit_attempts = np.random.choice([0, 1, 2, 3, 4, 5], n_samples,
                                    p=[0.30, 0.25, 0.20, 0.10, 0.08, 0.07])
    
    # Age
    age = np.random.normal(40, 12, n_samples)
    age = np.clip(age, 18, 80)
    
    # Gender
    gender = np.random.choice([0, 1], n_samples, p=[0.48, 0.52])
    
    # Stress level (1-10)
    stress_level = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n_samples,
                                   p=[0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.14, 0.14, 0.12, 0.12])
    
    # Target: Nicotine dependence (Fagerström score >= 5 indicates moderate-high dependence)
    fagerstrom_score = (
        (cigs_per_day >= 15).astype(int) +
        (time_to_first <= 30).astype(int) +
        (difficulty_refraining >= 4).astype(int) +
        (hardest_cigarette == 1).astype(int) +
        smoke_when_sick +
        (quit_attempts >= 2).astype(int)
    )
    
    nicotine_dependence = (fagerstrom_score >= 4).astype(int)
    
    # Add noise
    noise_idx = np.random.choice(n_samples, size=int(0.05*n_samples), replace=False)
    nicotine_dependence[noise_idx] = 1 - nicotine_dependence[noise_idx]
    
    df = pd.DataFrame({
        'cigs_per_day': cigs_per_day,
        'time_to_first': time_to_first,
        'difficulty_refraining': difficulty_refraining,
        'hardest_cigarette': hardest_cigarette,
        'smoke_when_sick': smoke_when_sick,
        'years_smoking': years_smoking,
        'quit_attempts': quit_attempts,
        'age': age,
        'gender': gender,
        'stress_level': stress_level,
        'nicotine_dependence': nicotine_dependence
    })
    return df

# ------------------- Screen/Internet Addiction Dataset -------------------
def generate_screen_addiction_data(n_samples=5000, random_state=42):
    """
    Predict Internet/Screen Addiction risk based on usage patterns
    """
    np.random.seed(random_state)
    
    # Daily screen time (hours)
    screen_time_hours = np.random.normal(6, 3, n_samples)
    screen_time_hours = np.clip(screen_time_hours, 0, 20)
    
    # Social media hours per day
    social_media_hours = np.random.normal(3, 2, n_samples)
    social_media_hours = np.clip(social_media_hours, 0, 12)
    
    # Gaming hours per day
    gaming_hours = np.random.normal(2, 2, n_samples)
    gaming_hours = np.clip(gaming_hours, 0, 16)
    
    # Loss of control (1-10)
    loss_of_control = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], n_samples,
                                      p=[0.06, 0.06, 0.08, 0.10, 0.12, 0.14, 0.14, 0.12, 0.10, 0.08])
    
    # Neglect of daily activities
    neglect_activities = np.random.binomial(1, 0.30, n_samples)
    
    # Sleep disruption
    sleep_disruption = np.random.binomial(1, 0.40, n_samples)
    
    # Failed reduction attempts
    reduction_attempts = np.random.choice([0, 1, 2, 3, 4, 5], n_samples,
                                         p=[0.35, 0.25, 0.18, 0.10, 0.07, 0.05])
    
    # Preoccupation with screens
    preoccupation = np.random.binomial(1, 0.35, n_samples)
    
    # Using to escape problems
    escapism = np.random.binomial(1, 0.40, n_samples)
    
    # Withdrawal symptoms when offline
    withdrawal_symptoms = np.random.binomial(1, 0.25, n_samples)
    
    # Age
    age = np.random.normal(28, 12, n_samples)
    age = np.clip(age, 13, 65)
    
    # Gender
    gender = np.random.choice([0, 1], n_samples, p=[0.48, 0.52])
    
    # Employment status (0=student/unemployed, 1=employed)
    employed = np.random.binomial(1, 0.65, n_samples)
    
    # Target: Screen addiction (based on Young's Internet Addiction Test criteria)
    addiction_score = (
        (screen_time_hours >= 8).astype(int) +
        (loss_of_control >= 7).astype(int) +
        neglect_activities +
        sleep_disruption +
        (reduction_attempts >= 2).astype(int) +
        preoccupation +
        escapism +
        withdrawal_symptoms
    )
    
    screen_addiction = (addiction_score >= 5).astype(int)
    
    # Add noise
    noise_idx = np.random.choice(n_samples, size=int(0.05*n_samples), replace=False)
    screen_addiction[noise_idx] = 1 - screen_addiction[noise_idx]
    
    df = pd.DataFrame({
        'screen_time_hours': screen_time_hours,
        'social_media_hours': social_media_hours,
        'gaming_hours': gaming_hours,
        'loss_of_control': loss_of_control,
        'neglect_activities': neglect_activities,
        'sleep_disruption': sleep_disruption,
        'reduction_attempts': reduction_attempts,
        'preoccupation': preoccupation,
        'escapism': escapism,
        'withdrawal_symptoms': withdrawal_symptoms,
        'age': age,
        'gender': gender,
        'employed': employed,
        'screen_addiction': screen_addiction
    })
    return df

if __name__ == "__main__":
    print("Generating synthetic datasets for Addiction Risk Assessment...")
    print("="*50)
    
    try:
        alcohol_df = generate_alcohol_data()
        alcohol_df.to_csv("alcohol_data.csv", index=False)
        print(f"✓ Saved alcohol_data.csv ({len(alcohol_df)} samples)")
        print(f"  - Alcohol disorder prevalence: {alcohol_df['alcohol_disorder'].mean():.2%}")
        
        nicotine_df = generate_nicotine_data()
        nicotine_df.to_csv("nicotine_data.csv", index=False)
        print(f"✓ Saved nicotine_data.csv ({len(nicotine_df)} samples)")
        print(f"  - Nicotine dependence prevalence: {nicotine_df['nicotine_dependence'].mean():.2%}")
        
        screen_df = generate_screen_addiction_data()
        screen_df.to_csv("screen_addiction_data.csv", index=False)
        print(f"✓ Saved screen_addiction_data.csv ({len(screen_df)} samples)")
        print(f"  - Screen addiction prevalence: {screen_df['screen_addiction'].mean():.2%}")
        
        print("\n✅ All datasets generated successfully!")
        
    except Exception as e:
        print(f"\n❌ Error generating data: {str(e)}")
        print("Please check the error message above.")