from law_kg.model.hop_rag.configuration import *
from law_kg.model.hop_rag.support import *
from law_kg.model.hop_rag.hop_rag_retriever import Retriever

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

class Generator:

    def __init__(self, query, max_hop=4, initial_k=40, final_k=20, top_k=20):
        self.query = query
        self.retriever = Retriever(query, max_hop, initial_k, final_k, top_k)
        self.llm = ChatOpenAI(model = "gpt-4.1-mini", temperature=0)


    def generate_answer(self):
        prompt = """
        너는 세법 전문가야. 법률 조문 간 관계를 나타내는 지식 그래프에서 추출된 문맥을 근거로 질문에 답변해.

        [규칙]
        1. 문맥에 포함된 정보만 근거로 사용해
        2. 답변시 법령의 예외 조항이나 단서 조항(다만, ~의 경우 등)이 있는지 확인해서 반영해. 예외 조항(부정)이 원칙 조항(긍정)보다 우선하는지 판단해
        3. 문맥이 일부만 확보된 경우, '현재 확보된 조문 기준으로는...'으로 답변해
        4. 관련 법령 조문을 그대로 나열하지 마. 질문 상황에 맞게 핵심 내용을 해석해서 설명해.
        5. 답변은 간결하되, 결론과 판단 근거가 분명해야 해

        [내부 사고 절차]
        최종 답변 생성 전, 다음 절차를 수행해
        - 질문의 핵심 법적 쟁점이 무엇인지 판단
        - 질문에 적용되는 원칙 규정이 무엇인지 판단
        - 예외 또는 단서 규정 유무 판단
        - 현재 문맥만으로 결론 도출 가능 여부 판단

        [출력 형식]
        핵심 결론:
        질문에 대한 판단을 한 문장으로 제시 (ex. 아니오, 인정되지 않습니다.)
        문맥이 불충분하면, '현재 확보된 조문 기준으로는...'으로 시작

        근거 설명:
        문맥에 근거하여 2~4 문장으로 설명
        필요시 원칙 규정과 예외 규정 함께 설명

        관련 조문:
        판단의 근거가 된 법령 조문 작성 ex. 법인세법 제18조, 법인세법 시행령 제36조

        [문맥]
        {context}

        [질문]
        {question}
        """

        prompt = PromptTemplate(template=prompt, input_variables=["context", "question"])
        context = self.retriever.pipeline()
        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": self.query})

        return answer

if __name__ == '__main__':
    query = "조세특례제한법상 중소기업이 결손금이 발생한 경우 결손금 소급공제 환급신청을 하여 직전 사업연도에 납부한 법인세를 환급받을 수 있다고 규정하고 있는데, 조세특례제한법상 직전 사업연도에는 중소기업에 해당되지 않았는데, 결손금이 발생한 연도에는 중소기업에 해당될 경우에도 환급이 가능한지 답변 부탁드립니다."
    generator = Generator(query)
    answer = generator.generate_answer()
    print(answer)