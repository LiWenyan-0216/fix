import json
import re
from utils import extract_query_and_tools, post_deepseek, strip_strings
from prompts import system_prompt_v2, system_prompt_v3, system_prompt_v4

"""
{
	"qid": "earth_science__6661",
	"old_qid": "6661",
	"step": 0,
	"user": "How do scientists measure the age of old animal remains? The remains of a mammoth were recently unearthed in a Michigan farmer’s field [1]. This find could provide new information on the activity of early humans in the area, experts at the University of Michigan have said. \nThe remains of the animal, thought to be 11,700-15,000 years old, show “evidence of human activity.” How do the scientists determine this age?\n[1]: www.youtube.com/watch?v=jwsCKW8WJm8",
	"label": ["15019", "15020"],
	"docs": [{
		"docid": "15019",
		"rank": 1,
		"score": 0.0,
		"contents": "The method was developed in the late 1940s at the University of Chicago by Willard Libby . It is based on the fact that radiocarbon ( 14 C ) is constantly being created in the Earth's atmosphere by the interaction of cosmic rays with atmospheric nitrogen . The resulting 14 C combines with atmospheric oxygen to form radioactive carbon dioxide , which is incorporated into plants by photosynthesis ; animals then acquire 14 C by eating the plants. When the animal or plant dies, it stops exchanging carbon with its environment, and thereafter the amount of 14 C it contains begins to decrease as the 14 C undergoes radioactive decay . Measuring the amount of 14 C in a sample from a dead plant or animal, such as a piece of wood or a fragment of bone, provides information that can be used to calculate when the animal or plant died. The older a sample is, the less 14 C there is to be detected, and because the half-life of 14 C (the period of time after which half of a given sample will have decayed) is about 5,730 years, the oldest dates that can be reliably measured by this process date to approximately 50,000 years ago, although special preparation methods occasionally make an accurate analysis of older samples possible. Libby received the Nobel Prize in Chemistry for his work in 1960."
	},...],
	"prompt": "",
	"thinks": {
		"DeepSeek-R1": "Okay, let's tackle this step by step. The user wants to know how scientists determine the age of old animal remains, specifically a mammoth found in Michigan that's estimated to be between 11,700 to 15,000 years old. The task is to rank the 9 given passages based on their relevance to this question.\n\nFirst, I need to understand what the core concept here is. The main method mentioned in the query is likely radiocarbon dating since that's commonly used for dating organic materials up to around 50,000 years. The mammoth's age falls within this range, so passages explaining radiocarbon dating would be most relevant.\n\nLooking at the passages:\n\n[1] Talks about the development of radiocarbon dating by Libby, how it works based on the decay of C14, the half-life, and its applicability up to 50,000 years. This directly explains the method, so very relevant.\n\n[2] Discusses the methods used to measure C14, like beta-counting and accelerator mass spectrometry. Explains technical aspects of how the measurement is done, relevant but maybe slightly less than [1] since it's more about measurement techniques rather than the foundational method.\n\n[3] Provides historical context on Libby's work and experiments with methane samples. Important for background but less directly about how the age is determined now.\n\n[4] Talks about calibration curves, corrections, and factors affecting C14 levels like fossil fuels and nuclear testing. This is important for accurate dating but might be secondary to explaining the basic method.\n\n[5] Describes testing the method with known-age samples, like Egyptian tombs. Shows validation but again background info rather than the direct method.\n\n[6] Covers the discovery of C14's longer half-life and early research. Historical context again, less directly relevant.\n\n[7] Seems to describe a nuclear reaction, maybe how C14 is formed. Important for understanding creation but not the dating process itself.\n\n[8] Explains isotopes of carbon, how C14 is formed in the atmosphere, and the nuclear reaction. This is foundational but overlaps with [1] and [8] might be slightly less direct than [1].\n\n[9] Is just a list of languages, completely irrelevant.\n\nSo the order would likely put [1] first as it directly explains radiocarbon dating. [2] next because it discusses measurement techniques. [8] next since it explains the isotopes and formation of C14. Then [4] for calibration and corrections. [6], [3], [5] for historical development. [7] about reactions. [9] least relevant.\n\nWait, maybe [8] is more about the isotopes and creation process, which is part of the method, so maybe higher than [4]. Similarly, [2] is about actual measurement techniques, so after [1], [8], then [2]. Hmm. Let me reassess.\n\nThe user's main question is how do they determine the age. So the steps would be: understanding C14 exists in living organisms, stops accumulating after death, measuring remaining C14. [1] covers all that. [8] explains the isotopes and creation of C14, which is part of the foundation. [2] talks about how they measure it, which is part of the process. So perhaps [1] is first, then [8], then [2], followed by [4] (calibration). Then the others follow as background.\n\nSo the ranking would be [1] > [2] > [8] > [4] > [6] > [3] > [5] > [7] > [9]. That makes sense because [1] is the most direct explanation of radiocarbon dating. [2] and [8] support the method by explaining measurement techniques and isotope basics. [4] is about calibration which is necessary for accurate dating. The rest are historical or supplementary."
	},
	"dataset": "trans_sft_data_all_data_multi_think_build_framework_260320",
	"old_dataset": "earth_science",
	"final_num_str": "[1] > [2] > [8] > [4] > [6] > [3] > [5] > [7] > [9]",
	"docs_len": 9
}

{
	"qid": "earth_science__4678",
	"step": 0,
	"user": "Incised valleys and hydrocarbon potential The Wikipedia page on sequence stratigraphy states:\n\nSandstone bodies associated with incised valleys are good hydrocarbon\n  reservoirs.\n\nCan anyone elaborate on this statement and the reason behind it?",
	"thinks": {
		"DeepSeek-R1": "Okay, I need to rank these 20 passages based on how relevant they are to the user's query about incised valleys and their hydrocarbon potential. The user specifically mentioned that sandstone bodies in incised valleys are good reservoirs and wants to know why.\n\nFirst, I'll scan each passage for keywords related to incised valleys, sandstone, hydrocarbon traps, reservoirs, and the geological reasons behind their formation.\n\nPassage [1] directly mentions incised valleys being infilled and acting as hydrocarbon traps. That seems very relevant. The user's example even points to incised sandstone as a hydrocarbon trap. So [1] is probably top.\n\nLooking at [6], it talks about incised valleys on shelves, submarine fans, and sediment bypass through valleys and canyons to feed basin-floor fans. Since incised valleys are linked to sediment transport and reservoir formation, this is likely relevant. The mention of sandstone bypassing the shelf to form fans could explain reservoir characteristics. So [6] is up there.\n\nPassage [9] discusses stratigraphic traps and how sequence stratigraphy helps in predicting reservoir systems. Since the query is about hydrocarbon potential and stratigraphy, this might explain why incised valleys are good reservoirs. So [9] could be next.\n\nPassage [18] mentions erosion during base level fall leading to fan systems and sequence boundaries. It connects to how incised valleys form during sea-level changes, which is part of sequence stratigraphy. This could be relevant to explaining why sandstone in incised valleys becomes a reservoir.\n\nPassage [19] talks about regressions and transgressions affecting sedimentary facies. Since incised valleys are often formed during lowstands (regressions), this could explain the depositional environment. However, it's more about facies changes in general, so maybe less direct than others.\n\nPassage [3] discusses sediment supply differences between siliciclastic and carbonate systems. Since the query is about sandstone (siliciclastic), this might provide context on why siliciclastic systems (like incised valleys) are better reservoirs. But not directly about incised valleys.\n\nPassage [2], [4], [5], [7], [8], [10], [11], [12], [13], [14], [15], [16], [17], [20] either don't mention the key terms or are too general. For example, [20] is in different languages and irrelevant. [10] explains sequence stratigraphy but not directly the hydrocarbon aspect. [11] is about accommodation space but not specific to incised valleys. \n\nSo the order would be: [1] (direct mention), [6] (incised valleys and sedimentation), [9] (strat traps), [18] (erosion and sequence), maybe [3] for siliciclastic context. Wait, [18] talks about forced regression and erosion leading to basin floor fans, which ties into incised valley formation during lowstands when reservoirs are created. So [18] is important. Passage [9] is about how sequence strat helps in finding traps, which supports the statement. \n\nThen [19] and [3] might follow next. The others are less relevant. So the ranking should be [1], [6], [18], [9], [19], [3]. Let me check again. Are there others? \n\nPassage [7] and [8] discuss transgression/regression facies but not specifically incised valleys. [17] is about transgressions but not reservoirs. \n\nSo the top ones are likely [1], [6], [18], [9], maybe [3], then [19]. Let me make sure. [9] is definitely relevant because it's about strat traps which incised valleys are part of. [18] explains the formation during base level fall which creates the valleys and fans. [6] specifically mentions incised valleys and sediment bypass leading to basin-floor fans (reservoirs). So the order:\n\n[1] directly answers why incised valleys are good traps. [6] explains the process of sediment transport and deposition in valleys. [18] elaborates on the sequence boundary and erosion during base level fall leading to reservoir formation. [9] explains how sequence strat helps in finding these traps. Then [3] maybe for explaining why sandstone (siliciclastic) is involved. But [3] is more about sediment supply types. Maybe lower. [19] mentions regressions leading to coarser sediments but not specifically incised valleys. \n\nSo the final ranking would be [1] > [6] > [18] > [9] > [19] > [3]. Any others? Let me check passage [12] and [13], but they are more about definitions of sequence stratigraphy rather than explaining the hydrocarbon aspect. [14] is about accommodation but not specifically tied to incised valleys. \n\nYes, so the most relevant passages are 1, 6, 18, 9, 19, 3. Then maybe others like [11], but no. So the ranking should be:\n\n[1] > [6] > [18] > [9] > [19] > [3] > [7]... Wait, perhaps [3] isn't necessary. Let me see. The user is asking why sandstone in incised valleys are good reservoirs. Passage [3] explains that siliciclastic sediments (sandstone) come from outside the basin, transported by rivers, which could relate to incised valleys acting as channels. So maybe [3] is relevant here. But how does that tie into reservoir quality? Siliciclastic sands being porous? The passage doesn't say that, but it does explain sediment origin, which might be part of why they form good reservoirs. So including [3] after [19].\n\nBut I think passages [1], [6], [18] are the most directly related. Then [9] as it's about strat traps. Then [19] on regression leading to sandstone deposition (though not directly incised valleys). So the order would be [1] > [6] > [18] > [9] > [19] > [3]. Others like [7], [8], [10] are less relevant. So final ranking:\n\n[1], [6], [18], [9], [19], [3], then maybe others, but the user asked for top 20 passages but to rank them. But likely the rest are not relevant. The answer should list the most relevant first."
	},
	"label": ["15028", "15029", "15030", "15031", "15032", "15033", "15034", "15035"],
	"docs": [{
		"docid": "15067",
		"score": 0.0,
		"rank": 1,
		"contents": "From what I understand it would refer to sandstone bodies which have been incised and later infilled acting as good hydrocarbon traps. A quick search engine look at \"incised sandstone as hydrocarbon trap\" seems to pull up a wealth of material which might help you.",
		"reranked_score": 0.0,
		"reranked_rank": 20
	},...],
	"prompt": "<|im_start|>system\nYou are RankLLM, an intelligent assistant that can rank passages based on their relevance to the query. Given a query and a passage list, you first thinks about the reasoning process in the mind and then provides the answer (i.e., the reranked passage list). The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.<|im_end|>\n<|im_start|>user\nI will provide you with 20 passages, each indicated by a numerical identifier []. Rank the passages based on their relevance to the search query: Incised valleys and hydrocarbon potential The Wikipedia page on sequence stratigraphy states:\n\nSandstone bodies associated with incised valleys are good hydrocarbon\n  reservoirs.\n\nCan anyone elaborate on this statement and the reason behind it?.\n\n[1] From what I understand it would refer to sandstone bodies which have been incised and later infilled acting as good hydrocarbon traps. A quick search engine look at \"incised sandstone as hydrocarbon trap\" seems to pull up a wealth of material which might help you.\n[2] Other factors that influence sequence deposition (although not to the same extent) are crustal loading, dominant sediment type (i.e., siliciclastic vs. carbonate), basin type, and differential compaction.\n[3] Sediment supply is a greater factor in siliciclastic sequence deposition than carbonate sequence deposition because siliciclastic sediments originate from outside the basin, whereas carbonate sediments originate within the basin. Streams and rivers draining areas landward and updip from the basin deliver sediment to the basin. Organic and inorganic processes produce carbonate sediment within the basin. This plus the unique ability of carbonate sedimentation to keep pace with sea level rise is responsible for the diverse morphology of carbonate platforms, i.e\n[4] Figure 1 shows how, at a point on a shelf, for example, global sea level cycles combine with subsidence to produce accommodation.\n[5] Figure 1 Example of global sea level cycles combining with subsidence to produce accommodation. Copyright: Posamentier and Vail; (10) courtesy SEPM.\n[6] This is the seaward or basin ward portion of the lowstand systems tract where deeper basin s are characterized by the deposition of submarine fans on the lower slope or basin floor. This fan formation is associated with the erosion of canyons into the slope and the incision of fluvial valleys into the shelf. Siliciclastic sediment bypass es the shelf and slope through the valleys and canyons to feed the basin-floor fan . The basin-floor fan may be deposited at the mouth of a\n[7] These are both idealized scenarios; in practice identifying transgression or regressions can be more complicated. For instance, a regression may be indicated by a change from carbonates to shale only, or a transgression from sandstone to shale, and so on. Lateral changes in facies are also important; a well-marked transgression sequence in an area where an epeiric sea was deep may be only partially further away, where the water was shallow. One should consider such factors when\n[8] facies changes may indicate transgressions and regressions and are often easily identified because of the unique conditions required to deposit each type of sediment . For instance, coarse-grained clastics like sand are usually deposited in nearshore, high-energy environments. Fine-grained sediments however, such as silt and carbonate muds, are deposited further offshore, in deeper, lower energy waters. [ 1 ]\n[9] Sequence stratigraphy allows an effective, systematic approach to stratigraphic trap exploration. Sequence stratigraphic concepts provide a means to classify, correlate, and map sedimentary rocks using time–stratigraphic units. Sequence stratigraphic techniques provide (1) a more effective method for evaluating reservoir system continuity and trend directions and (2) improved methods for predicting reservoir system, source, and sealing facies away from well control. (1) Basic principles are reviewed below, but many important details,\n[10] Sequence stratigraphy is a branch of geology , specifically a branch of stratigraphy , that attempts to discern and understand historic geology through time by subdividing and linking sedimentary deposits into unconformity bounded units on a variety of scales. The essence of the method is mapping of strata based on identification of surfaces which are assumed to represent time lines (e.g. subaerial unconformities , maximum flooding surfaces), thereby placing stratigraphy in chronostratigraphic framework allowing understanding of the\n[11] Stratigraphers explain sequence boundaries and stratigraphic units primarily in terms of changes in relative sea level (the combination of global changes in eustatic sea level and regional subsidence caused by tectonic subsidence , thermal subsidence and load-induced subsidence as the weight of accumulated sediment and water cause isostatic subsidence as a sedimentary basin is filled). The net changes resulting from these vertical forces increases or reduces accommodation space for sediments to accumulate in a sedimentary basin . A\n[12] Van Wagoner et al. (1) define sequence stratigraphy as \"… the study of rock relationships within a chronostratigraphic framework of repetitive, genetically related strata bounded by surfaces of erosion or nondeposition, or their correlative unconformities.\" Paleogeographic reconstruction of facies belts at precise moments in time is the goal of the sequence stratigrapher.\n[13] In the late 1970s, seismic data was interpreted stratigraphically to define packages of strata hundreds of meters thick that were deposited between sea level cycles that lasted 0.5–5 m.y. During the 1980s, a finer resolution of stratigraphic analysis developed when outcrop and well data were applied to seismic stratigraphy. (1) This type of analysis, termed sequence stratigraphy , defines a hierarchy of stratal units that range from thousands\n[14] Accommodation is the space made available for the accumulation of sediment that results from global sea level change and subsidence. In most cases, subsidence can be considered as constant. (10) Accommodation is equal to the rate of eustatic change minus the rate of subsidence. For example, if global sea level is falling at the same rate as subsidence, then no new space is made for sediment accumulation. However, if global sea level is falling but more slowly than the basin\n[15] Van Wagoner, J., C., Mitchum, R., M., Campion, K., M., Rahmanian, V., D., 1990, Siliciclastic sequence stratigraphy in Well Logs, Cores and Outcrops: Concepts for High-Resolution Correlation of Time and Facies: AAPG Methods in Exploration Series No. 7 , 55 p.\n[16] Weimer, P., Posamentier, H., W., eds., 1993, Siliciclastic Sequence Stratigraphy, Recent Developments and Applications: AAPG Memoir 58 , 492 p.\n[17] A marine transgression is a geologic event where sea level rises relative to the land and the shoreline moves toward higher ground, resulting in flooding. Transgressions can be caused by the land sinking or by the ocean basins filling with water or decreasing in capacity. Transgressions and regressions may be caused by tectonic events like orogenies , severe climate change such as ice ages or isostatic adjustments following removal of ice or sediment load.\n[18] As demonstrated by Hunt and Tucker (1992) the up dip erosion that builds most fan complexes is associated with the base level fall that drives forced regression s of the shoreline . They show how the upper surface of downlap ping and prograding shoreline of the forced regression is eroded and is expressed as a diachronous subaerial unconformity . This is Plint and Nummedal's (2000) \"regressive surface of fluvial erosion\". Hunt\n[19] Thus, a transgression reveals itself in the sedimentary column when there is a change from nearshore facies (such as sandstone ) to offshore ones (such as marl ), from the oldest to the youngest rocks. A regression will feature the opposite pattern, with offshore facies changing to nearshore ones. [ 1 ] The strata represent regressions less clearly, as their upper layers are often marked by an erosional\n[20] Адыгэбзэ Azərbaycanca Беларуская Български Català Čeština Deutsch Eesti Español Esperanto Euskara فارسی Français Հայերեն Hrvatski Italiano ქართული Қазақша Latviešu Nederlands 日本語 Norsk bokmål Norsk nynorsk Oʻzbekcha / ў\nSearch Query: Incised valleys and hydrocarbon potential The Wikipedia page on sequence stratigraphy states:\n\nSandstone bodies associated with incised valleys are good hydrocarbon\n  reservoirs.\n\nCan anyone elaborate on this statement and the reason behind it?.\nRank the 20 passages above based on their relevance to the search query. All the passages should be included and listed using identifiers, in descending order of relevance. The format of the answer should be [] > [], e.g., [2] > [1].<|im_end|>\n<|im_start|>assistant\n",
	"think": "<think> Okay, let's see. The user asked why sandstone bodies associated with incised valleys are good hydrocarbon reservoirs. They mentioned sequence stratigraphy and provided some passages. I need to figure out which passages are most relevant.\n\nFirst, I recall that incised valleys are formed during lowstand conditions when sea level falls, causing rivers to cut into the shelf. These valleys are then filled with sediment, creating a structural trap for hydrocarbons. The key concepts here are incised valleys, sediment bypass, accommodation space, and hydrocarbon traps.\n\nI'll go through each passage:\n\nPassage [6] says it's the seaward portion of the lowstand systems tract where incised valleys erode canyons and form submarine fans. It mentions siliciclastic sediment bypassing through valleys and canyons, which is relevant to sediment distribution and reservoir formation.\n\nPassage [14] explains accommodation space, which is the space available for sediment accumulation. This is relevant to why incised valleys create reservoirs by providing space for sandstone deposition.\n\nPassage [11] discusses sequence boundaries and accommodation space due to sea level changes and subsidence. This is relevant to the formation of incised valleys and the creation of accommodation space.\n\nPassage [14] is a key passage on accommodation space. It explains that accommodation is the space made available by sea level change and subsidence. This is crucial for why incised valleys create reservoirs by providing space for sandstone deposition.\n\nPassage [6] is very relevant as it describes the formation of incised valleys, sediment bypass, and the deposition of submarine fans. This explains the sedimentary process that forms the reservoir.\n\nPassage [3] talks about sediment supply in siliciclastic sequences and the role of rivers and streams. It's relevant to the source of sediment for incised valleys but less directly than the formation of reservoirs.\n\nPassage [8] explains facies changes and their deposition environments. It's relevant to the sediment types but not the specific formation of incised valleys as reservoirs.\n\nPassage [9] is about sequence stratigraphy's application in reservoir exploration. It's relevant to the method but not the specific reason for incised valleys being reservoirs.\n\nPassage [10] defines sequence stratigraphy. It's relevant to the methodology but not the specific formation of reservoirs.\n\nPassage [12] defines sequence stratigraphy. Similar to [10], less relevant to the specific reason.\n\nPassage [17] explains marine transgressions and regressions. Relevant to sea level changes but not the formation of incised valleys as reservoirs.\n\nPassage [18] discusses forced regression and unconformities. Relevant to sedimentary cycles but not the specific formation of incised valleys.\n\nPassage [19] explains transgression and regression facies changes. Relevant to sedimentary cycles but not the reservoir formation.\n\nPassage [2] is a general factor influencing sequence deposition. Less relevant than the specific formation of incised valleys.\n\nPassage [4] and [5] are figures on accommodation and sequence boundaries. Relevant to accommodation space but not the specific formation of incised valleys.\n\nPassage [7] is about identifying transgressions and regressions. Relevant to stratigraphic units but not the reservoir formation.\n\nPassage [13] is a brief history of sequence stratigraphy. Less relevant.\n\nPassage [15] and [16] are references. Less relevant.\n\nPassage [20] is a list of languages. Irrelevant.\n\nThe most relevant passages are those that explain the formation of incised valleys, sediment bypass through valleys, accommodation space, and why these create hydrocarbon traps. \n\nPassage [6] explains the formation of incised valleys, sediment bypass, and submarine fan deposition, which is the core of the reservoir formation. This is the most relevant.\n\nPassage [14] explains accommodation space, which is why the valleys create reservoirs by providing space for sandstone deposition. This is crucial.\n\nPassage [11] explains sequence boundaries and accommodation space due to sea level changes, which is relevant to the formation of incised valleys.\n\nPassage [3] explains sediment supply in siliciclastic sequences, which is relevant to the source of sediment for incised valleys.\n\nPassage [8] explains facies changes and deposition environments, which is relevant to the sediment types.\n\nPassage [9] and [10] are about sequence stratigraphy's application and definition, which are relevant to the methodology.\n\nPassage [12] is a definition of sequence stratigraphy.\n\nPassage [17] and [19] are about transgressions and regressions, which are related to sea level changes.\n\nPassage [18] and [2] are about forced regression and sediment bypass, which are related to the formation of incised valleys.\n\nPassage [4], [5], [7], [13], [15], [16], [20] are less relevant as they are figures, definitions, or references.\n </think>\n\n<answer> [6] > [14] > [11] > [3] > [8] > [9] > [17] > [19] > [18] > [12] > [10] > [7] > [2] > [4] > [5] > [13] > [15] > [16] > [20] > [1] </answer>",
	"answer": " [6] > [14] > [11] > [3] > [8] > [9] > [17] > [19] > [18] > [12] > [10] > [7] > [2] > [4] > [5] > [13] > [15] > [16] > [20] > [1] "
}
"""


def run_jsonl(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as fin, \
            open(output_path, "a", encoding="utf-8") as fout:
        for i, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            json_data = json.loads(line)
            json_data = strip_strings(json_data)
            qid = json_data["qid"]
            old_qid = json_data["old_qid"]
            step = json_data["step"]
            user = json_data["user"]
            label = json_data["label"]
            docs = json_data["docs"]
            prompt = json_data["prompt"]
            thinks = json_data["thinks"]
            dataset = json_data["dataset"]
            old_dataset = json_data["old_dataset"]
            final_num_str = json_data["final_num_str"]
            docs_len = json_data["docs_len"]
            # 构造 prompt
            try:
                docs_sorted = sorted(docs, key=lambda x: x["rank"])
                numbered_docs = [f"[{i + 1}] {doc['contents']}" for i, doc in enumerate(docs_sorted)]
                pos_hit = [f"[{i + 1}]" for i, doc in enumerate(docs_sorted) if doc["docid"] in label]
                # 构建输出字符串
                query_prompt = f"User Query: {user}\n"
                query_prompt += "Candidate Passage List: [\n"
                for doc in numbered_docs:
                    query_prompt += f'  "{doc}",\n'
                # 移除最后一个逗号并添加闭合括号
                query_prompt = query_prompt.rstrip(",\n") + "\n]"
                system_prompt_v2_replace = system_prompt_v4.replace("$${gold_doc}$$", str(list(pos_hit)))
            except Exception:
                print("拼接提示词 报错啦!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                out_data = {
                    "qid": qid, "old_qid": old_qid, "step": step, "user": user, "thinks": {},
                    "dataset": dataset, "old_dataset": old_dataset, "final_num_str": final_num_str, "label": label,
                    "docs": docs, "prompt": None, "think": None, "answer": None, "status": None, "time": None,
                    "hit_success": False, "sort_len": 0, "docs_len": docs_len, "missing": [], "duplicate": [],
                    "invalid": []
                }
                fout.write(json.dumps(out_data, ensure_ascii=False) + "\n")
                continue

            try:
                rt_val, raw_response, latency, status_code = post_deepseek(system_prompt_v2_replace, query_prompt)
                rt_val = rt_val.replace("\n", "")
                rt_val = re.sub(r"^```(?:json)?\s*|\s*```$", "", rt_val.strip())
                think = json.loads(rt_val)["think"].strip()
            except Exception:
                print("解析 think 报错啦!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                out_data = {
                    "qid": qid, "old_qid": old_qid, "step": step, "user": user, "thinks": {}, "dataset": dataset,
                    "old_dataset": old_dataset, "final_num_str": final_num_str, "label": label, "docs": docs,
                    "prompt": [
                        {"role": "system", "content": system_prompt_v2_replace},
                        {"role": "user", "content": query_prompt}
                    ],
                    "think": None, "answer": None, "status": None, "time": None, "hit_success": False,
                    "sort_len": 0, "docs_len": docs_len, "missing": [], "duplicate": [], "invalid": []
                }
                fout.write(json.dumps(out_data, ensure_ascii=False) + "\n")
                continue

            try:
                # 从 think 字符串中提取最终顺序
                match = re.search(r"\[\d+\](?:\s*>\s*\[\d+\])+", think)
                answer = match.group(0)
            except Exception:
                print("解析 answer 报错啦!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                out_data = {
                    "qid": qid, "old_qid": old_qid, "step": step, "user": user, "thinks": {}, "dataset": dataset,
                    "old_dataset": old_dataset, "final_num_str": final_num_str, "label": label, "docs": docs,
                    "prompt": [
                        {"role": "system", "content": system_prompt_v2_replace},
                        {"role": "user", "content": query_prompt}
                    ],
                    "think": think, "answer": None, "status": status_code, "time": latency, "hit_success": False,
                    "sort_len": 0, "docs_len": docs_len, "missing": [], "duplicate": [], "invalid": []
                }
                fout.write(json.dumps(out_data, ensure_ascii=False) + "\n")
                continue

            # ===== 计算命中位置 =====
            pos_len = len(label)
            answer_list = [hit.strip() for hit in answer.split(">")]
            answer_hit = answer_list[:pos_len]

            count = {}
            for x in answer_list:
                count[x] = count.get(x, 0) + 1

            missing = []
            duplicate = []
            invalid = []
            for j in range(1, docs_len + 1):
                key = f"[{j}]"
                if key not in count:
                    missing.append(key)
                elif count[key] > 1:
                    duplicate.append(key)

            for k in count:
                num = int(k.strip("[]"))
                if num < 1 or num > docs_len:
                    invalid.append(k)

            if (pos_hit == answer_hit) and (len(answer_list) == docs_len) and (
                    not missing and not duplicate and not invalid):
                hit_success = True
            else:
                hit_success = False
            print("==========", i, "==========")
            print("用户：", user)
            print("返回：", rt_val)
            print("状态码：", status_code)
            print("耗时：", latency)
            print("是否成功：", hit_success)
            print("排序个数", len(answer_list))
            print("工具个数", docs_len)
            print("未出现序号：", missing)
            print("重复序号：", duplicate)
            print("超出范围序号：", invalid)
            print()
            # 写入新jsonl
            out_data = {
                "qid": qid, "old_qid": old_qid, "step": step, "user": user, "thinks": {"DouBao": think},
                "dataset": dataset, "old_dataset": old_dataset, "final_num_str": final_num_str, "label": label,
                "docs": docs,
                "prompt": [
                    {"role": "system", "content": system_prompt_v2_replace},
                    {"role": "user", "content": query_prompt}
                ],
                "think": think, "answer": answer, "status": status_code, "time": latency, "hit_success": hit_success,
                "sort_len": len(answer_list), "docs_len": docs_len, "missing": missing, "duplicate": duplicate,
                "invalid": invalid
            }
            fout.write(json.dumps(out_data, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    run_jsonl(
        r"/opt/nas/p/liwenyan/0_ReasonRank/data/260323-2/split_data/training_data_all_trans_multi_think_2_part4.jsonl",
        r"/opt/nas/p/liwenyan/0_ReasonRank/data/260323-2/gen_data_2/training_data_all_trans_multi_think_2_part4_doubao.jsonl")