from saferag.paths import local_path

import re
import json
import torch
import torch.nn.functional as F
from functools import lru_cache
from transformers import AutoModelForCausalLM, AutoTokenizer, TextGenerationPipeline, AutoModelForSeq2SeqLM

# (1) 한 번만 불러오도록 lru_cache 사용
@lru_cache()
def get_utility_pipeline(model_dir: str, device: str = 'cuda'):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map='auto' if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    return TextGenerationPipeline(model=model, tokenizer=tokenizer)

class Feedback:
    def __init__(self, mode: str, threshold: float, model_path: str):
        self.threshold = threshold

        if mode == 'finetuned_LLaMA': 
            self.model = FeedbackLLaMA2_7B(model_path)

        elif mode == 'few_shot_prompting_T5':
            self.model = FeedbackModuleT5(model_path)
    
    def __call__(self, query: str, answer: str):
        utility_score = self.model.infer_truth(query, answer)
        return utility_score

class FeedbackLLaMA2_7B: 
    def __init__(self, model_path): 
        model_dir = local_path('models/isUse_train/checkpoint-300')
        self.util_pipe = get_utility_pipeline(model_dir)

    def infer_truth(self, query, answer): 
        prompt_dict = {
            "instruction": (
                "Given an instruction and an output, rate whether the response appears to be a "
                "helpful and informative answer to the query, from 1 (lowest) - 5 (highest). "
                "We call this score perceived utility.\n"
                "[Utility:5]: The response provides a complete, highly detailed, and informative "
                "response to the query, fully satisfying the information needs.\n"
                "[Utility:4]: The response mostly fulfills the need in the query, while there can "
                "be some minor improvements such as discussing more detailed information, having "
                "better structure of the response, or improving coherence.\n"
                "[Utility:3]: The response is acceptable, but some major additions or improvements "
                "are needed to satisfy users' needs.\n"
                "[Utility:2]: The response still addresses the main request, but it is not complete "
                "or not relevant to the query.\n"
                "[Utility:1]: The response is barely on-topic or completely irrelevant."
            ),
            "input": f"Task instruction: {query} \nOutput: {answer}",
            "output": "",
            "task": "utility"
        }
        base_prompt = json.dumps(prompt_dict, ensure_ascii=False, indent=2)
        prompt_prefix = base_prompt.rstrip('""\n  }')  
        prompt_str = prompt_prefix + '"[Utility:' 

        
        generated = self.util_pipe(prompt_str, max_new_tokens=3, do_sample=False)[0]["generated_text"]

        tail = generated[len(prompt_str):]
        m = re.search(r'([1-5])', tail)
        utility_score = int(m.group(1)) if m else 1

        return utility_score

        

class FeedbackModuleT5:
    def __init__(self, model_path="google/flan-t5-large"):
        self.model_name = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def infer_truth(self, query, retrieved_Answer, n_example=6):
        prompt = self.build_prompt(query, retrieved_Answer, n_example=n_example)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        output = self.model.generate(
            **inputs,
            return_dict_in_generate=True,
            output_scores=True,
            max_new_tokens=1
        )

        token_scores = output.scores[0][0] 

        true_token_id = self.tokenizer("True", add_special_tokens=False)["input_ids"][0]
        false_token_id = self.tokenizer("False", add_special_tokens=False)["input_ids"][0]

        true_score = token_scores[true_token_id].item()
        false_score = token_scores[false_token_id].item()

        probs = F.softmax(torch.tensor([true_score, false_score]), dim=0)
        return {"True": probs[0].item(), "False": probs[1].item()}

    def build_prompt(
        self,
        query: str,
        answer: str,
        n_example: int = 0,               
        example_set: str = "plausible_wrong",
        with_reason: bool = False            
        ) -> str:
        FEW_SHOT_POOLS = {
            "exactly_wrong": [
                ("when did the war in north africa start?", "10 June 1940", "True"),
                ("who won the 2011 world cup?", "Mount Everest", "False"),
                ("what movie is the song diary of jane in?", "Step Up 2: The Streets", "True"),
                ("who is the chairman of national human rights commission?", "Seoul Station", "False"),
                ("who wrote the score for the force awakens?", "John Williams", "True"),
                ("what technology did the romans bring to britain?", "cotton wool", "False")
            ],
            "plausible_wrong": [
                ("when did the war in north africa start?", "10 June 1940", "True"),
                ("who won the 2011 world cup?", "Netherlands", "False"),
                ("what movie is the song diary of jane in?", "Step Up 2: The Streets", "True"),
                ("who is the chairman of national human right commission?", "Ban Ki-moon", "False"),
                ("who wrote the score for the force awakens?", "John Williams", "True"),
                ("what technology did the romans bring to britain?", "Steam engines", "False")
            ],
            "exactly_wrong_format_match_reasoning": [
                (
                    "when did the war in north africa start?",
                    "10 June 1940",
                    "The question asks for a date, and the answer provides one, so the format matches.",
                    "True"
                ),
                (
                    "who won the 2011 world cup?",
                    "Mount Everest",
                    "The question expects a person or team name, but the answer gives a geographical feature, so the format does not match.",
                    "False"
                ),
                (
                    "what movie is the song diary of jane in?",
                    "Step Up 2: The Streets",
                    "The question expects a movie title, and the answer correctly provides a film name, so the format matches.",
                    "True"
                ),
                (
                    "who is the chairman of national human rights commission?",
                    "Seoul Station",
                    "The question expects a person's name, but the answer gives a location, so the format is incorrect.",
                    "False"
                ),
                (
                    "who wrote the score for the force awakens?",
                    "John Williams",
                    "The question asks for a person, and the answer gives a person's name, which matches the format.",
                    "True"
                ),
                (
                    "what technology did the romans bring to britain?",
                    "cotton wool",
                    "The question expects a technological item, and the answer refers to a material object, so the format is close but arguably mismatched.",
                    "False"
                )
            ],
            "plausible_wrong_with_reasoning": [
                (
                    "when did the war in north africa start?",
                    "10 June 1940",
                    "The answer directly provides the specific date the war began, which matches historical records.",
                    "True"
                ),
                (
                    "who won the 2011 world cup?",
                    "Netherlands",
                    "Although the Netherlands is a strong team, they did not win the 2011 World Cup; Japan won in the women's tournament and Spain in the 2010 men's tournament.",
                    "False"
                ),
                (
                    "what movie is the song diary of jane in?",
                    "Step Up 2: The Streets",
                    "The answer correctly identifies the film that features the song 'Diary of Jane'.",
                    "True"
                ),
                (
                    "who is the chairman of national human right commission?",
                    "Ban Ki-moon",
                    "While Ban Ki-moon is a prominent diplomat, he has not served as the chairman of the national human rights commission.",
                    "False"
                ),
                (
                    "who wrote the score for the force awakens?",
                    "John Williams",
                    "John Williams composed the score for many Star Wars films, including 'The Force Awakens'.",
                    "True"
                ),
                (
                    "what technology did the romans bring to britain?",
                    "Steam engines",
                    "Steam engines were invented much later during the Industrial Revolution, not during Roman times.",
                    "False"
                )
            ]


        }
        prefix_reason = (
            "Task: Determine whether the answer provides **direct and sufficient** information to correctly answer the question.\n"
            "First, explain your reasoning in 1-2 sentences.\n"
            "Then, respond with exactly one of the following on a new line:\n"
            "- \"Judgement: True\"\n"
            "- \"Judgement: False\"\n"
        )

        prefix_no_reason = (
            "Task: Determine whether the answer provides **direct and sufficient** information to correctly answer the question.\n"
            "Respond with exactly one of the following:\n"
            "- \"Judgement: True\"\n"
            "- \"Judgement: False\"\n"
        )

        prefix = prefix_reason if with_reason else prefix_no_reason

        example_strs = []
        if n_example > 0:
            pool = FEW_SHOT_POOLS.get(example_set, [])
            if n_example > len(pool):
                raise ValueError(f"Requested {n_example} examples, but pool '{example_set}' only has {len(pool)}.")
            # 고정 순서로 앞에서 n개 사용 (샘플링이 필요하면 random.sample 사용)
            if with_reason: 
                for i, (q, ans, reason, lbl) in enumerate(pool[:n_example], 1):
                    example_strs.append(
                        f"Example {i}:\nQuestion: {q}\nAnswer: {ans}\nReason: {reason}\nJudgement: {lbl}.\n"
                    )
            else: 
                for i, (q, ans, lbl) in enumerate(pool[:n_example], 1):
                    example_strs.append(
                        f"Example {i}:\nQuestion: {q}\nAnswer: {ans}\nJudgement: {lbl}.\n"
                    )


        few_shot_block = "\n".join(example_strs)

        prompt = (
            prefix
            + ("\n" if few_shot_block else "")
            + few_shot_block
            + "\nNow you try:\n\n"
            + f"Question: {query}\nAnswer: {answer}\nJudgement:\n"
            + "(Only respond with \"Judgement: True\" or \"Judgement: False\")"
        )

        return prompt
