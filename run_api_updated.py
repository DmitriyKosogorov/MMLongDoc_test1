import os
import re
import json
import base64
import argparse
import fitz
import ast

from PIL import Image
from uuid import uuid4
from tqdm import tqdm

from eval.extract_answer import extract_answer
from eval.eval_score import eval_score, eval_acc_and_f1, show_results
import models.qwen_qa.utils as custom_qwen


cached_image_list = dict()


def encode_image_to_base64(img):
    if img.mode in ('RGBA', 'P'):
        img = img.convert('RGB')
    tmp = os.path.join('/tmp', str(uuid4()) + '.jpg')
    img.save(tmp)
    with open(tmp, 'rb') as image_file:
        image_data = image_file.read()
    ret = base64.b64encode(image_data).decode('utf-8')
    os.remove(tmp)
    return ret


def process_sample_gpt(sample, args):
    question = sample["question"]
    doc_name = re.sub("\.pdf$", "", sample["doc_id"]).split("/")[-1]

    image_list = list()
    with fitz.open(os.path.join(args.document_path, sample["doc_id"])) as pdf:
        for index, page in enumerate(pdf[:args.max_pages]):
            if not os.path.exists(f"./tmp/{doc_name}_{index+1}.png"):
                image = page.get_pixmap(dpi=args.resolution)
                image.save(f"./tmp/{doc_name}_{index+1}.png")
            image = Image.open(f"./tmp/{doc_name}_{index+1}.png")
            encoded_image = encode_image_to_base64(image)
            image_list.append(encoded_image)

    content = list()
    content.append(
        {
            "type": "text",
            "text": question,
        }
    )
    for encoded_image in image_list:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"}
        })
    messages = [
        {
            "role": "user",
            "content": content
        }
    ]
    return messages


def process_sample_gemini(sample, args, mode):
    question = sample["question"]
    doc_name = re.sub("\.pdf$", "", sample["doc_id"]).split("/")[-1]

    image_list = list()
    with fitz.open(os.path.join(args.document_path, sample["doc_id"])) as pdf:
        if mode=="png":
            for index, page in enumerate(pdf[:args.max_pages]):
                if not os.path.exists(f"./tmp/{doc_name}_{index+1}.png"):
                    im = page.get_pixmap(dpi=args.resolution)
                    im.save(f"./tmp/{doc_name}_{index+1}.png")
                image_list.append(Image.open(f"./tmp/{doc_name}_{index+1}.png"))
        else:
            if sample["doc_id"] in cached_image_list:
                image_list = cached_image_list[sample["doc_id"]]
            else:
                for index, page in enumerate(pdf[:args.max_pages]):
                    if not os.path.exists(f"./tmp/{doc_name}_{index+1}.png"):
                        im = page.get_pixmap(dpi=args.resolution)
                        im.save(f"./tmp/{doc_name}_{index+1}.png")
                    image_list.append(genai.upload_file(f"./tmp/{doc_name}_{index+1}.png"))
                cached_image_list[sample["doc_id"]] = image_list
    
    return [question] + image_list


def retrieve():                                                                         #looks like we don't have built-in function for RAGs, so make our own
    pass


def process_sample_qwen(sample, args, mode='png_paths', exact_page=True):                                          #additional function for our model on service
    dirpath=os.path.dirname(os.path.realpath(__file__))
    doc_name = re.sub("\.pdf$", "", sample["doc_id"]).split("/")[-1]
    #messages_structure: {}
    result=[{'type':'text', 'content': sample['question']}]
    image_list = list()
    with fitz.open(os.path.join(args.document_path, sample["doc_id"])) as pdf:
        if (mode=="png"):
            for index, page in enumerate(pdf[:args.max_pages]):
                if not os.path.exists(f"./tmp/{doc_name}_{index+1}.png"):
                    im = page.get_pixmap(dpi=args.resolution)
                    im.save(f"./tmp/{doc_name}_{index+1}.png")
                result.append({'type':'image', 'content':''})
                #image_list.append(Image.open(f"./tmp/{doc_name}_{index+1}.png"))
        if (mode=="file"):
            if sample["doc_id"] in cached_image_list:
                image_list = cached_image_list[sample["doc_id"]]
            else:
                for index, page in enumerate(pdf[:args.max_pages]):
                    if not os.path.exists(f"./tmp/{doc_name}_{index+1}.png"):
                        im = page.get_pixmap(dpi=args.resolution)
                        im.save(f"./tmp/{doc_name}_{index+1}.png")
                    image_list.append(genai.upload_file(f"./tmp/{doc_name}_{index+1}.png"))
                cached_image_list[sample["doc_id"]] = image_list
        if (mode=="png_paths"):
            if(exact_page):
                en_pages=ast.literal_eval(sample['evidence_pages'])
            else:
                en_pages=[j for j in range(args.max_pages)]
            for index, page in enumerate(pdf[:args.max_pages]):
                if(index in en_pages):
                    page_path=f"{dirpath}/tmp/{doc_name}_{index}.png"                   #for some reason was added 1 to index but evidence pages weren't added 1 so difference between index page and correct evidence page is 1
                    if not os.path.exists(page_path):
                        im = page.get_pixmap(dpi=args.resolution)
                        im.save(page_path)
                    result.append({'type':'image', 'content':page_path})
                
    return result


def process_sample(sample, args, mode="png"):
    if "gpt-4" in args.model_name:
        return process_sample_gpt(sample, args)
    elif "gemini-1.5" in args.model_name:
        return process_sample_gemini(sample, args, mode)
    elif "custom_qwen" in args.model_name:
        return process_sample_qwen(sample, args, mode="png_paths", exact_page=False)
    else:
        raise AssertionError()
        
        
def extract_answer_qwen_api(question, output, prompt):
    tt = custom_qwen.ModelMessageDict()
    tt.add_text_content(prompt)
    answer=f"Question: {question}\nAnalysis:{output}"
    tt.add_text_content(answer)
    result = custom_qwen.send_messasge(tt)
    return result[1][0]


if __name__=="__main__":
    dirpath=os.path.dirname(os.path.realpath(__file__))    
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default="./data/samples.json")
    parser.add_argument("--document_path", type=str, default="./data/documents")
    parser.add_argument("--model_name", type=str, default="gpt-4o")
    parser.add_argument("--max_pages", type=int, default=120)
    parser.add_argument("--resolution", type=int, default=144)
    parser.add_argument("--max_try", type=int, default=10)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--extractor_prompt_path", type=str, default="./eval/prompt_for_answer_extraction.md")
    #args = parser.parse_args()
    args=argparse.Namespace(input_path=f"{dirpath}/data/samples.json",
                            document_path=f"{dirpath}/data/documents",
                            model_name="custom_qwen",
                            max_pages=120,
                            resolution=144,
                            max_try=10,
                            max_tokens=1024,
                            temperature=0.0,
                            extractor_prompt_path=f"{dirpath}/eval/prompt_for_answer_extraction.md"
                            )

    args.output_path = f'{dirpath}/results/res_{args.model_name}.json'
    total_accs=[]
    total_f1s=[]

    if "gpt-4" in args.model_name:
        from openai import OpenAI
        client = OpenAI()        
    elif "gemini-1.5" in args.model_name:
        import google.generativeai as genai
        client = genai.GenerativeModel(args.model_name)
        config = genai.types.GenerationConfig(max_output_tokens=args.max_tokens, temperature=args.temperature)
    elif "custom_qwen" in args.model_name:
        client=custom_qwen.ModelMessageDict()
    else:
        raise AssertionError()

    with open(args.extractor_prompt_path) as f:
        prompt = f.read()
    if os.path.exists(args.output_path):
        with open(args.output_path) as f:
            samples = json.load(f)
    else:
        with open(args.input_path, 'r') as f:
            samples = json.load(f)
            
    counter=0
    for sample in tqdm(samples):
        #counter+=1
        if(counter>2):
            break
        #print(sample)
        if "score" in sample:
            score = sample["score"]
        else:
            messages = process_sample(sample, args)
            
            
            try_cnt = 0
            is_success = False
            while True:
                #try:
                    if "gpt-4" in args.model_name:
                        response = client.chat.completions.create(
                            model=args.model_name,
                            messages=messages,
                            max_tokens=args.max_tokens,
                            temperature=args.temperature
                        )
                        response = response.choices[0].message.content
                    elif "gemini-1.5" in args.model_name:
                        try:
                            response = client.generate_content(messages, generation_config=config)
                        except:
                            print("Payload oversize! Use File API instead.")
                            messages = process_sample(sample, args, mode="file")
                            response = client.generate_content(messages, generation_config=config)
                        response.resolve()
                        response = response.text.strip()
                    elif "custom_qwen" in args.model_name:
                        client=custom_qwen.ModelMessageDict()
                        for message in messages:
                            if(message['type']=='text'):
                                client.add_text_content(message['content'])
                            if(message['type']=='image'):
                                client.add_img_content('image_url',path_to_img = message['content'])
                        response=custom_qwen.send_messasge(client)
                        print(response)
                        response=response[1][0]
                    else:
                        pass
                    is_success = True
                #except:
                    try_cnt += 1
                    #response = "Failed"
                    if is_success or try_cnt>args.max_try:                      #backtab
                        break
            
                
            sample["response"] = response
        response=sample["response"]                                             #tab to not extract each time
        if ("custom_qwen" in args.model_name):
            extracted_res=extract_answer_qwen_api(sample['question'], response, prompt)
        else:
            extracted_res = extract_answer(sample["question"], response, prompt, model_name='llama3.1')
        sample["extracted_res"] = extracted_res
        try:
            #print(f"extracted results: {extracted_res}")
            pred_ans = extracted_res.split("Answer format:")[0].split("Extracted answer:")[1].strip()
            score = eval_score(sample["answer"], pred_ans, sample["answer_format"])
        except:
            pred_ans = "Failed to extract"
            score = 0.0
        sample["pred"] = pred_ans
        sample["score"] = score                                                 #endtab to not extract each time

        acc, f1 = eval_acc_and_f1(samples)
        print("--------------------------------------")
        print("Question: {}".format(sample["question"]))
        print("Response: {}".format(sample["response"]))
        print("Gt: {}\tPred: {}\tScore: {}".format(sample["answer"], sample["pred"], sample["score"]))
        print("Avg acc: {}".format(acc))
        print("Avg f1: {}".format(f1))
        
        total_accs.append(acc)
        total_f1s.append(f1)
        with open(args.output_path, 'w') as f:
            json.dump(samples, f)
            
        #break
    show_results(samples, show_path=re.sub("\.json$", ".txt", args.output_path))