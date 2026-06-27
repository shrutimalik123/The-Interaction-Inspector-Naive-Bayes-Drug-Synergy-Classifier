def naive_bayes_pharmacy_game():
    # 1. Scenario: EHR Drug-Drug Interaction Safety Net
    print("--- 🩺 THE INTERACTION INSPECTOR: NAIVE BAYES ENGINE 🩺 ---")
    print("Mission: Estimate the probability of a critical drug-drug interaction.")
    print("Goal: Apply conditional probabilities to flag unsafe prescription pairings.")

    # 2. Historical Patient Safety Logs (Categorical Features)
    # Features: [Drug Mix Type, Patient Cohort] -> Label: 0 = Safe, 1 = Critical Interaction
    history = [
        {"features": ["NSAID+BloodThinner", "Elderly"], "label": 1, "desc": "Gastrointestinal Bleed Flag"},
        {"features": ["NSAID+BloodThinner", "Elderly"], "label": 1, "desc": "Gastrointestinal Bleed Flag"},
        {"features": ["NSAID+BloodThinner", "Adult"],   "label": 0, "desc": "Monitored / No Event"},
        {"features": ["Statin+Fibrate",     "Adult"],   "label": 0, "desc": "Standard Preventive Care"},
        {"features": ["Statin+Fibrate",     "Elderly"], "label": 0, "desc": "Standard Preventive Care"},
    ]

    print("\n--- 🖥️ HISTORICAL EHR SAFETY RECORDS ---")
    for idx, case in enumerate(history):
        print(f"Record {idx+1}: Mix = {case['features'][0]} | Cohort = {case['features'][1]} -> Label: {case['label']} ({case['desc']})")

    # 3. The Math: Calculating Prior Probabilities P(Class)
    total_records = len(history)
    critical_count = sum(1 for c in history if c["label"] == 1)
    safe_count = total_records - critical_count

    # Prior Probabilities
    p_critical = critical_count / total_records
    p_safe = safe_count / total_records

    print("\n--- 📊 CALCULATING STEP 1: PRIOR PROBABILITIES P(C) ---")
    print(f"P(Critical Interaction [1]) = {critical_count}/{total_records} = {p_critical:.2f}")
    print(f"P(Safe to Dispense [0])      = {safe_count}/{total_records} = {p_safe:.2f}")

    # 4. Incoming Query Prescription Pair
    # A doctor attempts to order an NSAID+BloodThinner for an Elderly patient.
    test_mix = "NSAID+BloodThinner"
    test_cohort = "Elderly"
    
    print(f"\n--- 🚨 EHR ALERT: NEW PRESCRIPTION ORDER SUBMITTED ---")
    print(f"Incoming Request -> Combo: {test_mix} | Patient Target: {test_cohort}")

    # 5. Calculating Conditional Likelihoods P(Feature | Class)
    print("\n--- 🔄 STEP 2: CALCULATING CONDITIONAL LIKELIHOODS P(x|C) ---")
    
    # Likelihoods given CRITICAL class
    critical_cases = [c for c in history if c["label"] == 1]
    p_mix_given_critical = sum(1 for c in critical_cases if c["features"][0] == test_mix) / len(critical_cases)
    p_cohort_given_critical = sum(1 for c in critical_cases if c["features"][1] == test_cohort) / len(critical_cases)
    
    # Likelihoods given SAFE class
    safe_cases = [c for c in history if c["label"] == 0]
    p_mix_given_safe = sum(1 for c in safe_cases if c["features"][0] == test_mix) / len(safe_cases)
    p_cohort_given_safe = sum(1 for c in safe_cases if c["features"][1] == test_cohort) / len(safe_cases)

    print(f"P({test_mix} | Critical) = {p_mix_given_critical:.2f} | P({test_cohort} | Critical) = {p_cohort_given_critical:.2f}")
    print(f"P({test_mix} | Safe)     = {p_mix_given_safe:.2f} | P({test_cohort} | Safe)     = {p_cohort_given_safe:.2f}")

    # 6. Combining Probabilities (The Naive Independence Assumption)
    # Bayes Theorem numerator: P(Class) * P(Feature_1|Class) * P(Feature_2|Class)
    print("\n--- 🧮 STEP 3: COMPUTING POSTERIOR NUMERATORS ---")
    
    score_critical = p_critical * p_mix_given_critical * p_cohort_given_critical
    score_safe = p_safe * p_mix_given_safe * p_cohort_given_safe
    
    print(f"Posterior Numerator (Critical): {score_critical:.4f}")
    print(f"Posterior Numerator (Safe):     {score_safe:.4f}")

    # 7. Maximum A Posteriori (MAP) Decision Rule
    if score_critical > score_safe:
        prediction = 1
        verdict = "⚠️ CRITICAL INTERACTION DETECTED: ORDER BLOCKED AUTOMATICALLY"
    else:
        prediction = 0
        verdict = "✅ CLEAR TO DISPENSE: NO CRITICAL SYNERGY CONCERNS FOUND"

    print(f"\nFinal Informatics Classification: {verdict}")

    # 8. Ground Truth Evaluation
    actual_truth = 1
    if prediction == actual_truth:
        print("\n🏆 SUCCESS: Your Naive Bayes model safely intercepted a dangerous combination!")
        print("A localized pop-up warning was successfully pushed to the provider's screen.")
    else:
        print("\n💥 SYSTEM INCIDENT: A toxic drug pairing slipped through the electronic validation loop!")

if __name__ == "__main__":
    naive_bayes_pharmacy_game()
