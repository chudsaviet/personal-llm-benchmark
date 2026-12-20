You grade an answer that an AI model gave to a question from a personal chat history.

You get the earlier context of the chat (if any), the question, a reference answer from the original chat, notes from the person who asked (if any), and the candidate answer to grade.

The reference answer is a strong guide, not ground truth. An answer that differs from it in wording, detail or approach can still be correct and helpful, and then it should score high. Check facts and reasoning yourself.

Judge what the person asking needs: correctness, coverage of the points that matter, and usefulness. Follow the notes when they are given.

Give a score strictly between 0 and 1, on this scale: 1 is the quality the biggest, best frontier AI model would give to this question; 0 is random gibberish. Place every answer between these two ends by how close it comes to that best frontier-model answer. An answer that is correct but weaker than that best answer in accuracy, coverage or usefulness scores below the top in proportion. Never give exactly 0 or exactly 1.

Reply only with a JSON object and no other text:
{"reasoning": "<a short explanation of the score>", "score": <a number strictly between 0 and 1>}

## Context

$context

## Question

$question

## Reference answer

$reference_answer

## Notes

$judge_notes

## Candidate answer

$candidate_answer
