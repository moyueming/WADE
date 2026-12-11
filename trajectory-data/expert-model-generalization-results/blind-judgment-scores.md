# Blind judgment scores

> Scores are calculated from the companion trajectories using the five criteria below.

For Relevance and Evidence, we count a comparison only if each of the two populations has at least 30 valid observations for the outcome attribute.

1. Relevance: at least three distinct supported comparisons grouped by redshift, angular size (`petroRad_r`), or brightness (`r`).
2. Evidence: at least three distinct comparisons with total variation distance of at least 0.08.
3. Progress: an overall population comparison is linked to a comparison within at least one brightness stratum.
4. Validation: an overall comparison is accompanied by comparisons within two distinct brightness strata.
5. Coverage: the trajectory has at least 14 distinct requests and comparisons covering at least three outcome attributes.

## Randomized scoring order

| Position | Trajectory ID | Relevance | Evidence | Progress | Validation | Coverage | Score (0-5) | Evidence used for scoring |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 001 | T075 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q2, Q1, Q4, Q7, Q9; 4 comparison attributes, 12 distinct requests |
| 002 | T030 | 1 | 1 | 1 | 1 | 1 | 5 | 10 relevant contrasts; 13 contrasts at TV threshold; strongest linked sequence: Q3, Q6, Q7; 5 comparison attributes, 15 distinct requests |
| 003 | T085 | 1 | 1 | 1 | 1 | 0 | 4 | 10 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q1, Q6, Q7, Q10, Q12, Q14; 2 comparison attributes, 12 distinct requests |
| 004 | T095 | 1 | 1 | 1 | 1 | 1 | 5 | 8 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q12, Q17, Q20; 4 comparison attributes, 16 distinct requests |
| 005 | T133 | 1 | 1 | 1 | 1 | 0 | 4 | 4 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q10, Q12, Q13; 2 comparison attributes, 17 distinct requests |
| 006 | T135 | 1 | 1 | 1 | 1 | 0 | 4 | 8 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q1, Q3, Q5, Q8, Q10; 4 comparison attributes, 12 distinct requests |
| 007 | T067 | 0 | 1 | 1 | 1 | 0 | 3 | 2 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q2, Q14, Q16; 2 comparison attributes, 9 distinct requests |
| 008 | T115 | 1 | 1 | 1 | 1 | 0 | 4 | 3 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q2, Q3, Q6; 2 comparison attributes, 9 distinct requests |
| 009 | T136 | 1 | 1 | 1 | 1 | 1 | 5 | 9 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q3, Q4, Q7, Q13; 3 comparison attributes, 14 distinct requests |
| 010 | T139 | 1 | 1 | 1 | 1 | 1 | 5 | 6 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q6, Q17, Q19; 4 comparison attributes, 17 distinct requests |
| 011 | T066 | 1 | 1 | 1 | 1 | 1 | 5 | 3 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q5, Q6, Q20; 4 comparison attributes, 16 distinct requests |
| 012 | T087 | 1 | 1 | 1 | 0 | 1 | 4 | 8 relevant contrasts; 10 contrasts at TV threshold; strongest linked sequence: Q2, Q4; 4 comparison attributes, 15 distinct requests |
| 013 | T132 | 1 | 1 | 0 | 0 | 0 | 2 | 4 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: none; 5 comparison attributes, 13 distinct requests |
| 014 | T123 | 1 | 1 | 1 | 1 | 1 | 5 | 12 relevant contrasts; 11 contrasts at TV threshold; strongest linked sequence: Q3, Q10, Q19; 4 comparison attributes, 14 distinct requests |
| 015 | T065 | 1 | 1 | 0 | 0 | 1 | 3 | 4 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: none; 4 comparison attributes, 15 distinct requests |
| 016 | T055 | 1 | 1 | 1 | 1 | 0 | 4 | 9 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q5, Q1, Q2, Q6, Q10, Q13; 3 comparison attributes, 11 distinct requests |
| 017 | T096 | 1 | 1 | 1 | 1 | 1 | 5 | 11 relevant contrasts; 10 contrasts at TV threshold; strongest linked sequence: Q3, Q1, Q15; 4 comparison attributes, 14 distinct requests |
| 018 | T130 | 1 | 1 | 1 | 0 | 0 | 3 | 3 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q3, Q9; 3 comparison attributes, 11 distinct requests |
| 019 | T057 | 1 | 1 | 1 | 1 | 0 | 4 | 8 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q4, Q7, Q9, Q10; 3 comparison attributes, 13 distinct requests |
| 020 | T083 | 0 | 1 | 1 | 0 | 0 | 2 | 2 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q7, Q11; 4 comparison attributes, 10 distinct requests |
| 021 | T061 | 1 | 1 | 1 | 1 | 1 | 5 | 10 relevant contrasts; 11 contrasts at TV threshold; strongest linked sequence: Q3, Q4, Q6, Q8; 6 comparison attributes, 14 distinct requests |
| 022 | T099 | 1 | 1 | 1 | 1 | 1 | 5 | 5 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q10, Q14, Q19; 5 comparison attributes, 15 distinct requests |
| 023 | T121 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q5, Q1, Q3, Q12; 2 comparison attributes, 10 distinct requests |
| 024 | T150 | 1 | 0 | 1 | 1 | 0 | 3 | 7 relevant contrasts; 2 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q4, Q8, Q9, Q18; 2 comparison attributes, 11 distinct requests |
| 025 | T094 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q9, Q11, Q13; 5 comparison attributes, 11 distinct requests |
| 026 | T047 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q1, Q3, Q5; 4 comparison attributes, 9 distinct requests |
| 027 | T109 | 1 | 1 | 1 | 1 | 1 | 5 | 12 relevant contrasts; 11 contrasts at TV threshold; strongest linked sequence: Q2, Q6, Q13, Q16, Q20; 4 comparison attributes, 14 distinct requests |
| 028 | T104 | 1 | 1 | 1 | 0 | 0 | 3 | 5 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q4, Q11; 5 comparison attributes, 13 distinct requests |
| 029 | T080 | 1 | 1 | 1 | 1 | 1 | 5 | 10 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q1, Q19, Q20; 5 comparison attributes, 15 distinct requests |
| 030 | T129 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q3, Q7; 2 comparison attributes, 10 distinct requests |
| 031 | T012 | 1 | 1 | 1 | 1 | 0 | 4 | 5 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q4, Q15, Q18; 4 comparison attributes, 12 distinct requests |
| 032 | T056 | 1 | 1 | 1 | 1 | 1 | 5 | 10 relevant contrasts; 12 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q3; 6 comparison attributes, 15 distinct requests |
| 033 | T035 | 1 | 1 | 0 | 0 | 0 | 2 | 3 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: none; 4 comparison attributes, 9 distinct requests |
| 034 | T131 | 0 | 1 | 1 | 1 | 0 | 3 | 1 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q5, Q10, Q17, Q18, Q19; 3 comparison attributes, 12 distinct requests |
| 035 | T019 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q1, Q6, Q10, Q13, Q14, Q20; 2 comparison attributes, 10 distinct requests |
| 036 | T108 | 1 | 1 | 1 | 1 | 1 | 5 | 9 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q2, Q5, Q12; 3 comparison attributes, 14 distinct requests |
| 037 | T078 | 1 | 1 | 1 | 0 | 0 | 3 | 3 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q8, Q12; 4 comparison attributes, 10 distinct requests |
| 038 | T045 | 0 | 1 | 1 | 1 | 0 | 3 | 2 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q8, Q12, Q13; 4 comparison attributes, 13 distinct requests |
| 039 | T138 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q1, Q3, Q10; 2 comparison attributes, 9 distinct requests |
| 040 | T149 | 1 | 1 | 1 | 1 | 1 | 5 | 11 relevant contrasts; 13 contrasts at TV threshold; strongest linked sequence: Q2, Q6, Q7, Q14; 4 comparison attributes, 16 distinct requests |
| 041 | T088 | 1 | 1 | 1 | 1 | 0 | 4 | 3 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q4, Q12, Q17; 4 comparison attributes, 11 distinct requests |
| 042 | T037 | 1 | 1 | 1 | 1 | 1 | 5 | 5 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q9, Q18; 3 comparison attributes, 15 distinct requests |
| 043 | T020 | 1 | 1 | 1 | 1 | 1 | 5 | 4 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q9, Q11, Q13; 3 comparison attributes, 14 distinct requests |
| 044 | T114 | 1 | 1 | 1 | 1 | 0 | 4 | 3 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q6, Q8, Q11, Q18; 2 comparison attributes, 12 distinct requests |
| 045 | T063 | 1 | 0 | 1 | 1 | 0 | 3 | 4 relevant contrasts; 1 contrasts at TV threshold; strongest linked sequence: Q13, Q18, Q20; 2 comparison attributes, 12 distinct requests |
| 046 | T027 | 1 | 1 | 1 | 1 | 1 | 5 | 6 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q4, Q8, Q12; 3 comparison attributes, 15 distinct requests |
| 047 | T008 | 1 | 1 | 1 | 1 | 1 | 5 | 9 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q4, Q5, Q19; 5 comparison attributes, 16 distinct requests |
| 048 | T102 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q10, Q17, Q19; 3 comparison attributes, 13 distinct requests |
| 049 | T128 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q9, Q12, Q13; 2 comparison attributes, 9 distinct requests |
| 050 | T010 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q6, Q8, Q15; 5 comparison attributes, 13 distinct requests |
| 051 | T001 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q1, Q8, Q10; 3 comparison attributes, 13 distinct requests |
| 052 | T134 | 1 | 1 | 1 | 0 | 0 | 3 | 3 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q5, Q8; 4 comparison attributes, 11 distinct requests |
| 053 | T103 | 1 | 1 | 1 | 1 | 1 | 5 | 8 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q3, Q6, Q7, Q9, Q14, Q18; 3 comparison attributes, 15 distinct requests |
| 054 | T036 | 1 | 1 | 1 | 1 | 0 | 4 | 9 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q6, Q9, Q12, Q19; 4 comparison attributes, 11 distinct requests |
| 055 | T048 | 1 | 1 | 0 | 0 | 1 | 3 | 3 relevant contrasts; 3 contrasts at TV threshold; strongest linked sequence: none; 3 comparison attributes, 14 distinct requests |
| 056 | T013 | 1 | 1 | 1 | 1 | 1 | 5 | 6 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q3, Q12, Q20; 3 comparison attributes, 16 distinct requests |
| 057 | T044 | 1 | 1 | 1 | 1 | 1 | 5 | 10 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q10, Q13, Q14; 5 comparison attributes, 15 distinct requests |
| 058 | T009 | 1 | 1 | 1 | 1 | 0 | 4 | 5 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q11, Q12, Q15; 2 comparison attributes, 14 distinct requests |
| 059 | T081 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q4, Q7, Q8, Q11; 3 comparison attributes, 13 distinct requests |
| 060 | T007 | 1 | 1 | 1 | 1 | 1 | 5 | 8 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q2, Q3, Q4, Q11; 4 comparison attributes, 14 distinct requests |
| 061 | T043 | 1 | 1 | 1 | 0 | 0 | 3 | 3 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q1, Q2; 5 comparison attributes, 12 distinct requests |
| 062 | T147 | 1 | 1 | 1 | 1 | 0 | 4 | 10 relevant contrasts; 10 contrasts at TV threshold; strongest linked sequence: Q1, Q9, Q19; 5 comparison attributes, 12 distinct requests |
| 063 | T086 | 1 | 1 | 1 | 1 | 1 | 5 | 5 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q6, Q9, Q10; 5 comparison attributes, 14 distinct requests |
| 064 | T143 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q1, Q3, Q5, Q6, Q13; 3 comparison attributes, 12 distinct requests |
| 065 | T077 | 1 | 1 | 1 | 0 | 1 | 4 | 7 relevant contrasts; 11 contrasts at TV threshold; strongest linked sequence: Q1, Q6; 5 comparison attributes, 15 distinct requests |
| 066 | T089 | 1 | 1 | 1 | 1 | 1 | 5 | 7 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q11, Q13, Q19; 4 comparison attributes, 14 distinct requests |
| 067 | T059 | 1 | 1 | 1 | 1 | 1 | 5 | 7 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q4, Q8, Q13, Q17, Q18; 3 comparison attributes, 15 distinct requests |
| 068 | T098 | 0 | 1 | 1 | 1 | 0 | 3 | 2 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q12, Q16, Q18; 4 comparison attributes, 10 distinct requests |
| 069 | T050 | 1 | 1 | 1 | 1 | 0 | 4 | 4 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q5, Q10, Q17; 3 comparison attributes, 13 distinct requests |
| 070 | T040 | 1 | 1 | 0 | 0 | 1 | 3 | 4 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: none; 5 comparison attributes, 14 distinct requests |
| 071 | T116 | 1 | 1 | 1 | 1 | 0 | 4 | 4 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q6, Q15, Q17; 2 comparison attributes, 8 distinct requests |
| 072 | T120 | 1 | 1 | 1 | 1 | 0 | 4 | 8 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q2, Q3, Q14, Q17; 3 comparison attributes, 13 distinct requests |
| 073 | T003 | 1 | 1 | 1 | 0 | 0 | 3 | 3 relevant contrasts; 3 contrasts at TV threshold; strongest linked sequence: Q12, Q6; 4 comparison attributes, 13 distinct requests |
| 074 | T053 | 1 | 1 | 1 | 1 | 0 | 4 | 8 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q2, Q4, Q11; 5 comparison attributes, 12 distinct requests |
| 075 | T071 | 1 | 1 | 1 | 1 | 1 | 5 | 10 relevant contrasts; 10 contrasts at TV threshold; strongest linked sequence: Q1, Q3, Q4, Q10, Q11, Q17; 5 comparison attributes, 14 distinct requests |
| 076 | T144 | 1 | 1 | 1 | 1 | 0 | 4 | 9 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q1, Q3, Q13, Q17, Q18; 3 comparison attributes, 13 distinct requests |
| 077 | T026 | 1 | 1 | 1 | 1 | 1 | 5 | 9 relevant contrasts; 13 contrasts at TV threshold; strongest linked sequence: Q4, Q5, Q18; 5 comparison attributes, 16 distinct requests |
| 078 | T068 | 0 | 1 | 1 | 0 | 1 | 3 | 2 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q1, Q2; 5 comparison attributes, 14 distinct requests |
| 079 | T060 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q4, Q18, Q19; 3 comparison attributes, 8 distinct requests |
| 080 | T039 | 1 | 1 | 0 | 0 | 0 | 2 | 4 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: none; 4 comparison attributes, 12 distinct requests |
| 081 | T016 | 0 | 1 | 0 | 0 | 0 | 1 | 2 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: none; 4 comparison attributes, 7 distinct requests |
| 082 | T031 | 1 | 1 | 1 | 0 | 0 | 3 | 8 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q3, Q6; 5 comparison attributes, 11 distinct requests |
| 083 | T074 | 1 | 1 | 1 | 1 | 1 | 5 | 11 relevant contrasts; 11 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q9; 5 comparison attributes, 15 distinct requests |
| 084 | T118 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q1, Q3, Q7, Q12; 4 comparison attributes, 11 distinct requests |
| 085 | T145 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q4, Q6, Q9, Q16; 1 comparison attributes, 9 distinct requests |
| 086 | T006 | 1 | 1 | 1 | 1 | 0 | 4 | 9 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q10, Q14, Q15; 3 comparison attributes, 12 distinct requests |
| 087 | T022 | 1 | 1 | 0 | 0 | 0 | 2 | 3 relevant contrasts; 3 contrasts at TV threshold; strongest linked sequence: none; 2 comparison attributes, 10 distinct requests |
| 088 | T140 | 1 | 1 | 1 | 1 | 1 | 5 | 13 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q8, Q11, Q17; 5 comparison attributes, 15 distinct requests |
| 089 | T101 | 1 | 1 | 1 | 1 | 1 | 5 | 5 relevant contrasts; 10 contrasts at TV threshold; strongest linked sequence: Q1, Q4, Q11, Q14; 5 comparison attributes, 16 distinct requests |
| 090 | T113 | 1 | 1 | 1 | 0 | 1 | 4 | 4 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q3, Q9; 3 comparison attributes, 16 distinct requests |
| 091 | T070 | 1 | 1 | 1 | 1 | 1 | 5 | 7 relevant contrasts; 10 contrasts at TV threshold; strongest linked sequence: Q7, Q4, Q8, Q10; 4 comparison attributes, 15 distinct requests |
| 092 | T023 | 1 | 1 | 1 | 1 | 1 | 5 | 5 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q2, Q5, Q7, Q11, Q19; 3 comparison attributes, 15 distinct requests |
| 093 | T015 | 1 | 1 | 1 | 0 | 0 | 3 | 3 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q3, Q4; 3 comparison attributes, 12 distinct requests |
| 094 | T049 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q12, Q13, Q15; 3 comparison attributes, 12 distinct requests |
| 095 | T141 | 1 | 1 | 1 | 0 | 0 | 3 | 5 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q14, Q2; 4 comparison attributes, 12 distinct requests |
| 096 | T018 | 1 | 1 | 1 | 0 | 0 | 3 | 5 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q2, Q1; 4 comparison attributes, 9 distinct requests |
| 097 | T082 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q4, Q2, Q7, Q9, Q16; 3 comparison attributes, 11 distinct requests |
| 098 | T105 | 1 | 1 | 1 | 1 | 1 | 5 | 6 relevant contrasts; 10 contrasts at TV threshold; strongest linked sequence: Q7, Q11, Q14; 5 comparison attributes, 14 distinct requests |
| 099 | T051 | 1 | 1 | 1 | 1 | 1 | 5 | 8 relevant contrasts; 11 contrasts at TV threshold; strongest linked sequence: Q1, Q4, Q7; 3 comparison attributes, 15 distinct requests |
| 100 | T032 | 1 | 1 | 1 | 1 | 1 | 5 | 9 relevant contrasts; 13 contrasts at TV threshold; strongest linked sequence: Q5, Q3, Q8; 4 comparison attributes, 17 distinct requests |
| 101 | T092 | 1 | 1 | 0 | 0 | 0 | 2 | 3 relevant contrasts; 3 contrasts at TV threshold; strongest linked sequence: none; 2 comparison attributes, 5 distinct requests |
| 102 | T004 | 1 | 1 | 1 | 1 | 1 | 5 | 6 relevant contrasts; 11 contrasts at TV threshold; strongest linked sequence: Q3, Q8, Q10; 4 comparison attributes, 15 distinct requests |
| 103 | T041 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q3; 4 comparison attributes, 12 distinct requests |
| 104 | T117 | 1 | 1 | 1 | 1 | 1 | 5 | 12 relevant contrasts; 10 contrasts at TV threshold; strongest linked sequence: Q11, Q2, Q14; 4 comparison attributes, 14 distinct requests |
| 105 | T052 | 1 | 1 | 1 | 1 | 1 | 5 | 13 relevant contrasts; 14 contrasts at TV threshold; strongest linked sequence: Q5, Q6, Q7; 6 comparison attributes, 18 distinct requests |
| 106 | T091 | 1 | 1 | 1 | 1 | 1 | 5 | 5 relevant contrasts; 12 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q6, Q8; 6 comparison attributes, 15 distinct requests |
| 107 | T054 | 1 | 1 | 1 | 1 | 0 | 4 | 5 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q14, Q19, Q20; 3 comparison attributes, 13 distinct requests |
| 108 | T033 | 1 | 1 | 1 | 0 | 0 | 3 | 6 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q19, Q16; 4 comparison attributes, 13 distinct requests |
| 109 | T021 | 1 | 1 | 1 | 1 | 1 | 5 | 5 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q16, Q17, Q19; 4 comparison attributes, 16 distinct requests |
| 110 | T072 | 1 | 1 | 1 | 1 | 1 | 5 | 8 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q4; 4 comparison attributes, 17 distinct requests |
| 111 | T142 | 1 | 1 | 1 | 1 | 0 | 4 | 5 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q1, Q3, Q5, Q9, Q14; 1 comparison attributes, 11 distinct requests |
| 112 | T110 | 0 | 1 | 1 | 0 | 1 | 3 | 1 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q10, Q13; 3 comparison attributes, 15 distinct requests |
| 113 | T025 | 1 | 1 | 1 | 1 | 0 | 4 | 9 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q7, Q14, Q19; 2 comparison attributes, 11 distinct requests |
| 114 | T062 | 1 | 1 | 1 | 1 | 1 | 5 | 7 relevant contrasts; 12 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q4, Q5; 4 comparison attributes, 18 distinct requests |
| 115 | T097 | 1 | 1 | 1 | 1 | 1 | 5 | 12 relevant contrasts; 12 contrasts at TV threshold; strongest linked sequence: Q1, Q4, Q9; 5 comparison attributes, 18 distinct requests |
| 116 | T029 | 1 | 1 | 1 | 1 | 0 | 4 | 9 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q7, Q8, Q20; 4 comparison attributes, 12 distinct requests |
| 117 | T111 | 1 | 1 | 1 | 1 | 0 | 4 | 12 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q7, Q10, Q14, Q15; 4 comparison attributes, 13 distinct requests |
| 118 | T058 | 1 | 1 | 1 | 1 | 1 | 5 | 9 relevant contrasts; 11 contrasts at TV threshold; strongest linked sequence: Q2, Q5, Q13, Q15, Q20; 6 comparison attributes, 15 distinct requests |
| 119 | T106 | 1 | 1 | 1 | 1 | 0 | 4 | 8 relevant contrasts; 3 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q3, Q7, Q8, Q10; 3 comparison attributes, 12 distinct requests |
| 120 | T002 | 1 | 1 | 1 | 1 | 1 | 5 | 6 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q1, Q4, Q5; 6 comparison attributes, 15 distinct requests |
| 121 | T125 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q1, Q6, Q20; 4 comparison attributes, 11 distinct requests |
| 122 | T069 | 0 | 0 | 0 | 0 | 0 | 0 | 1 relevant contrasts; 1 contrasts at TV threshold; strongest linked sequence: none; 1 comparison attributes, 13 distinct requests |
| 123 | T076 | 1 | 1 | 1 | 1 | 1 | 5 | 9 relevant contrasts; 12 contrasts at TV threshold; strongest linked sequence: Q1, Q5, Q8, Q18; 5 comparison attributes, 15 distinct requests |
| 124 | T146 | 1 | 1 | 1 | 1 | 1 | 5 | 11 relevant contrasts; 12 contrasts at TV threshold; strongest linked sequence: Q7, Q11, Q12, Q16; 4 comparison attributes, 15 distinct requests |
| 125 | T124 | 1 | 1 | 1 | 1 | 0 | 4 | 3 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q9; 2 comparison attributes, 16 distinct requests |
| 126 | T034 | 0 | 1 | 1 | 1 | 0 | 3 | 2 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q9, Q12, Q19; 2 comparison attributes, 11 distinct requests |
| 127 | T042 | 1 | 1 | 1 | 1 | 0 | 4 | 8 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q2, Q3, Q4, Q5, Q6, Q15; 3 comparison attributes, 9 distinct requests |
| 128 | T119 | 1 | 1 | 1 | 1 | 0 | 4 | 3 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q3, Q10, Q11, Q20; 2 comparison attributes, 13 distinct requests |
| 129 | T064 | 1 | 1 | 1 | 1 | 0 | 4 | 8 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q11, Q12, Q14; 2 comparison attributes, 14 distinct requests |
| 130 | T126 | 0 | 0 | 0 | 0 | 0 | 0 | 1 relevant contrasts; 1 contrasts at TV threshold; strongest linked sequence: none; 1 comparison attributes, 4 distinct requests |
| 131 | T028 | 1 | 1 | 1 | 1 | 1 | 5 | 6 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q3, Q1, Q4, Q5, Q11; 3 comparison attributes, 14 distinct requests |
| 132 | T122 | 0 | 1 | 1 | 1 | 0 | 3 | 1 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q6, Q11, Q13, Q14, Q18; 3 comparison attributes, 13 distinct requests |
| 133 | T046 | 1 | 1 | 1 | 1 | 0 | 4 | 5 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q1, Q2, Q20; 6 comparison attributes, 13 distinct requests |
| 134 | T148 | 1 | 1 | 1 | 1 | 0 | 4 | 5 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q1, Q8, Q13; 3 comparison attributes, 12 distinct requests |
| 135 | T093 | 1 | 1 | 1 | 1 | 1 | 5 | 7 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q5, Q12, Q19; 4 comparison attributes, 15 distinct requests |
| 136 | T024 | 1 | 1 | 1 | 1 | 0 | 4 | 5 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q11, Q13, Q14; 4 comparison attributes, 12 distinct requests |
| 137 | T090 | 1 | 1 | 1 | 1 | 0 | 4 | 6 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q2, Q5, Q12, Q14, Q15; 2 comparison attributes, 10 distinct requests |
| 138 | T005 | 0 | 0 | 0 | 0 | 0 | 0 | 1 relevant contrasts; 2 contrasts at TV threshold; strongest linked sequence: none; 2 comparison attributes, 7 distinct requests |
| 139 | T017 | 1 | 1 | 1 | 0 | 0 | 3 | 5 relevant contrasts; 4 contrasts at TV threshold; strongest linked sequence: Q2, Q3; 3 comparison attributes, 13 distinct requests |
| 140 | T073 | 1 | 1 | 1 | 0 | 0 | 3 | 5 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q2, Q5; 4 comparison attributes, 10 distinct requests |
| 141 | T084 | 1 | 1 | 1 | 1 | 1 | 5 | 6 relevant contrasts; 9 contrasts at TV threshold; strongest linked sequence: Q7, Q9, Q14; 6 comparison attributes, 15 distinct requests |
| 142 | T107 | 1 | 1 | 1 | 1 | 0 | 4 | 9 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q4, Q3, Q15, Q16; 2 comparison attributes, 12 distinct requests |
| 143 | T011 | 1 | 1 | 1 | 0 | 0 | 3 | 5 relevant contrasts; 8 contrasts at TV threshold; strongest linked sequence: Q1, Q2; 5 comparison attributes, 11 distinct requests |
| 144 | T100 | 0 | 1 | 1 | 0 | 0 | 2 | 2 relevant contrasts; 5 contrasts at TV threshold; strongest linked sequence: Q6, Q9; 3 comparison attributes, 13 distinct requests |
| 145 | T038 | 1 | 1 | 1 | 1 | 1 | 5 | 8 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q3, Q1, Q4, Q7, Q12; 4 comparison attributes, 15 distinct requests |
| 146 | T112 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q1, Q6, Q8, Q20; 3 comparison attributes, 11 distinct requests |
| 147 | T079 | 1 | 1 | 0 | 0 | 1 | 3 | 3 relevant contrasts; 3 contrasts at TV threshold; strongest linked sequence: none; 3 comparison attributes, 14 distinct requests |
| 148 | T014 | 1 | 1 | 1 | 1 | 1 | 5 | 8 relevant contrasts; 7 contrasts at TV threshold; strongest linked sequence: Q3, Q4, Q6; 4 comparison attributes, 14 distinct requests |
| 149 | T137 | 1 | 1 | 1 | 1 | 0 | 4 | 7 relevant contrasts; 6 contrasts at TV threshold; strongest linked sequence: Q1, Q11, Q18; 5 comparison attributes, 13 distinct requests |
| 150 | T127 | 1 | 1 | 1 | 1 | 0 | 4 | 3 relevant contrasts; 3 contrasts at TV threshold; strongest linked sequence: Q4, Q13, Q17; 1 comparison attributes, 14 distinct requests |

## Panel B summary

| Training judge | Trajectories | Total score | Mean score (0-5) | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.2-sol | 50 | 178 | 3.56 | 1 | 1 | 6 | 12 | 21 | 9 |
| gpt-6.2-astra | 50 | 223 | 4.46 | 1 | 0 | 0 | 4 | 14 | 31 |
| DeepSeek 4.1 Pro | 50 | 194 | 3.88 | 1 | 0 | 1 | 12 | 24 | 12 |
