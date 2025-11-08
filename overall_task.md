Based on the current repo, I'd like to implement a new idea to solve logic questions in dataset @data:
- Create a new dir 'adaptive-order' inside the root project dir. Inside there will be two ways to solve logic questions. Details will be given later
  - Solve with external solvers (similar to pipeline in @translate_solve)
  - Solve with COT
- All results of all steps will be saved at @results, organized be LLM_name/dataset/method(solver&cot)/w&w/o adaptive_order 
- You should reuse existing code/pipeline as much as possible, the args taken in by Solve with external solvers/Solve with COT should be exactly same as translate_solve unless necessary changes are required
- You can reuse @translate_solve/utils
- Note to restructure the code repo if needed
- Note in this project, ProntoQA will use sl=LP, ProofWriter will use sl=FOL, LogicalDeduction will use sl=SAT
- Detail pipeline of Solve with COT (given a question)
  - Adaptive-Order: Prompt LLM to reorganize the order of premises in the input question @data so that may be better solved. (Nothing else but reorder! Do not change other formats). And save the output @results. Note that the output format will be exactly same as questions in @data apart from the order of premises. In this step, the prompt should be able to configed seperately @adaptive-order-prompt-cot.txt. Note there should be an option in args to determine whether to reorder for ablation study. If adaptive=false then simple copy the original question over as output
  - Translate: Translate the question from natural language to symbolic language, and save the output(a string) @results including original question and gold answer, reordered question, translated output. Currently please reuse the prompt of @translate_solve/step1_translate.py
    Note that  a Logic question from LogicalDeduction will take all Context: ${context}
    Question: ${question}
    Options: ${options} as input, and a Logic question from @data/ProntoQA or ProofWriter will only take in
    Context: ${context}
    Question: ${question}
  - Solve: Solve with cot. Input translated question {translated_question} and output reasoning and final answer. Store all previous steps' output and the 'reasoning' 'final answer'. 
    - Note the final answer should be an alphabet option 'A'/'B'... 
    - So you should map final answer extracted from LLM output to the option if returned True/False.etc
  - Evaluate
- Detail pipeline of Solve with external solver  (given a question)
  - Adaptive-Order: Prompt LLM to reorganize the order of premises in the input question @data so that may be better solved. (Nothing else but reorder! Do not change other formats). And save the output @results. Note that the output format will be exactly same as questions in @data apart from the order of premises. In this step, the prompt should be able to configed seperately @adaptive-order-prompt-solver.txt. Note there should be an option in args to determine whether to reorder for ablation study. If adaptive=false then simple copy the original question over as output
  - Translate: Just copy over the file @translate_solve/step1_translate.py
  - Solve: Just copy over the file @translate_solve/step2_solve.py 
  - Evaluate: Just copy over the file @translate_solve/step3_evaluate.py Note to preserve the error type analysis as in @translate_solve