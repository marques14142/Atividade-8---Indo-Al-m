from transformers import pipeline

question_answerer = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

context = r"""
The FIFA World Cup 2022 took place in Qatar. Argentina won the tournament after defeating France in the final.
Lionel Messi was the best player of the tournament and played a crucial role in Argentina's victory. The final match
ended 3-3 and Argentina won on penalties. Kylian Mbappe was the top scorer, but Messi was awarded the Golden Ball.
"""

# Pergunta 1: Campeão
result1 = question_answerer(
    question="Who won the FIFA World Cup 2022?",
    context=context
)

# Pergunta 2: Melhor jogador
result2 = question_answerer(
    question="Who was the best player of the FIFA World Cup 2022?",
    context=context
)

print("Question 1: Who won the FIFA World Cup 2022?")
print(f"Answer: '{result1['answer']}', score: {round(result1['score'], 4)}, start: {result1['start']}, end: {result1['end']}\n")

print("Question 2: Who was the best player of the FIFA World Cup 2022?")
print(f"Answer: '{result2['answer']}', score: {round(result2['score'], 4)}, start: {result2['start']}, end: {result2['end']}\n")

# Integrantes do grupo
print("Integrantes do grupo:")
print("- Nilton Costa Marques Junior")
print("- Vinicius Antonio Franceloso")
print("- Vitor Antonio Franceloso")
print("- Ivanildo Hiago Lisboa")