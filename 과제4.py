import time
import math
import hashlib
from collections import Counter

# 주의: bitarray, mmh3 라이브러리 설치 필요
# 터미널에 다음 명령어 입력: pip install bitarray mmh3
try:
    from bitarray import bitarray
    import mmh3
except ImportError:
    print("필수 라이브러리가 없습니다. 터미널에서 'pip install bitarray mmh3'를 실행해주세요.")
    exit()

# ==========================================
# 1. Bloom Filter 구현
# ==========================================
class BloomFilter:
    def __init__(self, size, hash_count):
        """
        size: 비트 배열의 크기 (m)
        hash_count: 해시 함수의 개수 (k)
        """
        self.size = size
        self.hash_count = hash_count
        self.bit_array = bitarray(size)
        self.bit_array.setall(0) # 모두 0으로 초기화

    def add(self, item):
        """스트림에서 들어온 원소를 Bloom Filter에 추가"""
        item_str = str(item).encode('utf-8')
        for i in range(self.hash_count):
            # mmh3를 사용하여 시드(seed)값을 다르게 주어 다수의 해시 함수 효과를 냄
            index = mmh3.hash(item_str, seed=i) % self.size
            self.bit_array[index] = 1

    def check(self, item):
        """원소가 존재하는지 근사 판정"""
        item_str = str(item).encode('utf-8')
        for i in range(self.hash_count):
            index = mmh3.hash(item_str, seed=i) % self.size
            if self.bit_array[index] == 0:
                return False # 하나라도 0이면 절대 없음 (Definitely not in set)
        return True # 모두 1이면 있을 가능성 높음 (Possibly in set)


# ==========================================
# 2. Count-Min Sketch 구현
# ==========================================
class CountMinSketch:
    def __init__(self, width, depth):
        """
        width: 열의 개수 (w) - 오차의 크기 결정
        depth: 행의 개수 (d) - 오차 발생 확률 결정
        """
        self.width = width
        self.depth = depth
        # d x w 크기의 2차원 배열(테이블)을 0으로 초기화
        self.table = [[0] * width for _ in range(depth)]

    def add(self, item):
        """스트림에서 들어온 원소의 빈도를 증가시킴"""
        item_str = str(item).encode('utf-8')
        for i in range(self.depth):
            index = mmh3.hash(item_str, seed=i) % self.width
            self.table[i][index] += 1

    def estimate(self, item):
        """원소의 빈도를 근사 추정하여 반환"""
        item_str = str(item).encode('utf-8')
        min_estimate = float('inf')
        for i in range(self.depth):
            index = mmh3.hash(item_str, seed=i) % self.width
            min_estimate = min(min_estimate, self.table[i][index])
        return min_estimate


# ==========================================
# 3. 데이터 스트림 제너레이터 (스트리밍 환경 모사)
# ==========================================
def movielens_stream_generator(num_records=100000):
    """
    실제 데이터셋 파일(ratings.dat)이 없을 경우를 대비해
    스트리밍 형태의 더미 데이터를 생성하는 제너레이터입니다.
    (실제 과제 시에는 이 부분을 CSV 파일을 한 줄씩 읽는 코드로 변경하면 됩니다)
    """
    import random
    print(f"[{num_records}개의 스트림 데이터 생성을 시작합니다...]")
    for _ in range(num_records):
        user_id = random.randint(1, 6040)
        movie_id = random.randint(1, 3900)
        # Yield를 사용하여 데이터를 한 번에 다 메모리에 올리지 않고 한 줄씩 반환
        yield user_id, movie_id

# ==========================================
# 4. 성능 실험 실행 로직
# ==========================================
def run_experiments():
    total_stream_size = 100000 # 10만 건 테스트
    
    print("\n" + "="*50)
    print("실험 1: Bloom Filter 성능 테스트")
    print("="*50)
    
    # 보고서 파라미터 (m=1,000,000, k=5)
    bf = BloomFilter(size=1000000, hash_count=5)
    ground_truth_set = set() # 실제 100% 정확도 계산용
    
    start_time = time.time()
    
    # 스트림 처리 (한 줄씩)
    for user_id, movie_id in movielens_stream_generator(total_stream_size):
        item_key = f"{user_id}_{movie_id}"
        
        # 1. Ground Truth 저장
        ground_truth_set.add(item_key)
        # 2. Bloom Filter에 추가
        bf.add(item_key)
        
    process_time = time.time() - start_time
    
    # FPR(False Positive Rate) 계산을 위한 테스트
    # 실제 삽입되지 않은 더미 아이템 10000개로 테스트
    false_positives = 0
    test_size = 10000
    for i in range(test_size):
        test_item = f"dummy_{i}"
        # 실제로는 없는데 Bloom Filter가 있다고 판정하면 오차 발생
        if bf.check(test_item) and (test_item not in ground_truth_set):
            false_positives += 1
            
    fpr = (false_positives / test_size) * 100
    
    print(f"- 고유 아이템 삽입 수: {len(ground_truth_set)}개")
    print(f"- 처리 시간: {process_time:.4f}초")
    print(f"- 실제 메모리 사용량 (비트배열): {bf.bit_array.length() / (8 * 1024):.2f} KB")
    print(f"- 추정 False Positive Rate (오차율): {fpr:.2f}%")


    print("\n" + "="*50)
    print("실험 2: Count-Min Sketch 성능 테스트")
    print("="*50)
    
    # 보고서 파라미터 (w=10000, d=5)
    cms = CountMinSketch(width=10000, depth=5)
    ground_truth_dict = Counter()
    
    start_time = time.time()
    
    # 영화별 조회수 카운팅 스트림 처리
    for _, movie_id in movielens_stream_generator(total_stream_size):
        ground_truth_dict[movie_id] += 1
        cms.add(movie_id)
        
    process_time = time.time() - start_time
    
    # 정확도 비교
    total_relative_error = 0
    for movie_id, actual_count in ground_truth_dict.items():
        estimated_count = cms.estimate(movie_id)
        # (추정치 - 실제값) / 실제값
        error = abs(estimated_count - actual_count) / actual_count if actual_count > 0 else 0
        total_relative_error += error
        
    mean_relative_error = (total_relative_error / len(ground_truth_dict)) * 100
    
    print(f"- 고유 영화 등장 수: {len(ground_truth_dict)}개")
    print(f"- 처리 시간: {process_time:.4f}초")
    print(f"- CMS 행렬 메모리: {(10000 * 5 * 4) / 1024:.2f} KB (가정)")
    print(f"- 평균 상대 오차 (Mean Relative Error): {mean_relative_error:.2f}%")

if __name__ == "__main__":
    run_experiments()
