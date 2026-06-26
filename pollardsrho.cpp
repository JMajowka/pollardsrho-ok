/******************************************************************************************************
* This file is part of the Pollard's Rho distribution: (https://github.com/lucaselblanc/pollardsrho) *
* Copyright (c) 2024, 2026 Lucas Leblanc.                                                            *
* Distributed under the MIT software license, see the accompanying.                                  *
* file COPYING or https://www.opensource.org/licenses/mit-license.php.                               *
******************************************************************************************************/

/*****************************************
* Pollard's Rho Algorithm for SECP256K1  *
* Written by Lucas Leblanc               *
******************************************/

/* --- POLLARD'S RHO LAMBDA (ρλ) --- */

#include "secp256k1.h"
#include <signal.h>
#include <fstream>

constexpr uint256_t N = { 0xBFD25E8CD0364141ULL, 0xBAAEDCE6AF48A03BULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL };
constexpr uint256_t P = { 0xFFFFFFFEFFFFFC2FULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL };
constexpr uint64_t ONE_MONT[4] = { 0x00000001000003D1ULL, 0x0ULL, 0x0ULL, 0x0ULL };
constexpr uint64_t SUB2_FP[4] = { 0xFFFFFFFEFFFFFC2DULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL };
constexpr uint64_t ZERO[4] = {0x0ULL, 0x0ULL, 0x0ULL, 0x0ULL};

const std::string& RED      = "\033[91m";
const std::string& GREEN    = "\033[92m";
const std::string& BLUE     = "\033[94m";
const std::string& CYAN     = "\033[38;5;39m";
const std::string& DARK_PINK= "\033[38;2;140;70;140m";
const std::string& PINK     = "\033[35m";
const std::string& ORANGE   = "\033[38;2;255;128;0m";
const std::string& RESET    = "\033[0m";

const char* BASE_58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

// ─── Checkpoint ───────────────────────────────────────────────────────────────
static std::string g_checkpoint_file;

// FIX 3: flag atômica usada pelo signal handler (async-signal-safe)
static volatile sig_atomic_t g_signal_received = 0;

struct Buffers {
    uint64_t* scalarStepsG;
    uint64_t* scalarStepsH;
};

struct WalkState {
    uint256_t a, b;
    std::mt19937_64 rng;
    ECPointJacobian R;
    Buffers* buffers;
    uint32_t walk_id;
    uint64_t snapshot_steps;
    uint64_t snapshot_x[4];
    uint64_t prev_x1[4];
    uint64_t prev_x2[4];
};

struct MurmurHash3 {
    size_t operator()(uint64_t x) const {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return x;
    }
};

struct DPEntry {
    uint256_t a;
    uint256_t b;
    uint64_t  x;
};

// ─── Tipo da dp_table ─────────────────────────────────────────────────────────
using DPTable = phmap::parallel_flat_hash_map<
    uint64_t,
    std::vector<DPEntry>,
    MurmurHash3,
    phmap::priv::hash_default_eq<uint64_t>,
    std::allocator<std::pair<const uint64_t, std::vector<DPEntry>>>,
    8,
    std::mutex
>;

// ─── Salva dp_table em arquivo binário ───────────────────────────────────────
// NOTA: chamado apenas depois que todas as threads pararam (sem race condition).
void save_dp_table(const DPTable& dp_table, const std::string& filename) {
    std::ofstream f(filename, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        std::cerr << RED << "[CHECKPOINT] Falha ao abrir arquivo para salvar: "
                  << filename << RESET << std::endl;
        return;
    }

    // Primeira passagem: conta buckets não-vazios
    uint64_t bucket_count = 0;
    for (const auto& kv : dp_table) {
        if (!kv.second.empty()) bucket_count++;
    }

    f.write(reinterpret_cast<const char*>(&bucket_count), sizeof(bucket_count));

    // Segunda passagem: escreve os dados
    for (const auto& kv : dp_table) {
        if (kv.second.empty()) continue;
        uint64_t key       = kv.first;
        uint64_t n_entries = static_cast<uint64_t>(kv.second.size());
        f.write(reinterpret_cast<const char*>(&key),       sizeof(key));
        f.write(reinterpret_cast<const char*>(&n_entries), sizeof(n_entries));
        for (const auto& entry : kv.second) {
            f.write(reinterpret_cast<const char*>(&entry.a), sizeof(entry.a));
            f.write(reinterpret_cast<const char*>(&entry.b), sizeof(entry.b));
            f.write(reinterpret_cast<const char*>(&entry.x), sizeof(entry.x));
        }
    }

    f.close();
    std::cout << ORANGE << "[CHECKPOINT] " << RESET << GREEN
              << bucket_count << " buckets salvos em: " << filename
              << RESET << std::endl;
}

// ─── Carrega dp_table de arquivo binário ─────────────────────────────────────
uint64_t load_dp_table(DPTable& dp_table, const std::string& filename) {
    std::ifstream f(filename, std::ios::binary);
    if (!f.is_open()) return 0;

    uint64_t bucket_count = 0;
    f.read(reinterpret_cast<char*>(&bucket_count), sizeof(bucket_count));
    if (f.fail() || bucket_count == 0) return 0;

    uint64_t total_entries = 0;
    for (uint64_t i = 0; i < bucket_count; i++) {
        uint64_t key = 0, n_entries = 0;
        f.read(reinterpret_cast<char*>(&key),       sizeof(key));
        f.read(reinterpret_cast<char*>(&n_entries), sizeof(n_entries));
        if (f.fail()) break;

        std::vector<DPEntry> entries(n_entries);
        for (uint64_t j = 0; j < n_entries; j++) {
            f.read(reinterpret_cast<char*>(&entries[j].a), sizeof(entries[j].a));
            f.read(reinterpret_cast<char*>(&entries[j].b), sizeof(entries[j].b));
            f.read(reinterpret_cast<char*>(&entries[j].x), sizeof(entries[j].x));
            if (f.fail()) break;
        }
        dp_table.emplace(key, std::move(entries));
        total_entries += n_entries;
    }

    f.close();
    return total_entries;
}

// ─── Signal handler: apenas sinaliza — sem I/O (async-signal-safe) ───────────
// FIX 3: nunca chama cout/save dentro do handler
static void signal_handler(int sig) {
    (void)sig;
    g_signal_received = 1;
}

void loading_bar(uint64_t current, uint64_t total, const std::string& label) {
    if (total == 0) return;
    float percent  = static_cast<float>(current) / static_cast<float>(total);
    int   barWidth = 40;
    int   pos      = static_cast<int>(barWidth * percent);
    std::cout << "\033[2A\r\033[J";
    std::cout << label << "\n";
    for (int i = 0; i < barWidth; ++i) {
        std::cout << BLUE << (i < pos ? "█" : "▒") << RESET;
    }
    std::cout << " " << std::fixed << std::setprecision(1)
              << (percent * 100.0f) << "%" << std::endl;
}

auto cores = std::thread::hardware_concurrency();
int  windowSize = 12;

void uint256_to_uint64_array(uint64_t* out, const uint256_t& value) {
    out[0] = value.limbs[0];
    out[1] = value.limbs[1];
    out[2] = value.limbs[2];
    out[3] = value.limbs[3];
}

std::string uint256_to_hex(const uint256_t& value) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 3; i >= 0; i--) {
        oss << std::setw(16) << value.limbs[i];
    }
    return oss.str();
}

std::string gradient_zeros(const std::string& hex,
                           const std::string& color_1,
                           const std::string& color_2) {
    size_t first_nonzero = hex.find_first_not_of('0');
    if (first_nonzero == std::string::npos) return color_1 + hex + RESET;
    return color_1 + hex.substr(0, first_nonzero) + RESET
         + color_2 + hex.substr(first_nonzero)    + RESET;
}

std::vector<unsigned char> hex_to_bytes(const std::string& hex) {
    if (hex.length() % 2 != 0)
        throw std::invalid_argument("The hexadecimal string must have n pairs of characters!");
    std::vector<unsigned char> bytes(hex.size() / 2);
    for (size_t i = 0; i < bytes.size(); i++) {
        bytes[i] = static_cast<unsigned char>(
            std::stoi(hex.substr(2 * i, 2), nullptr, 16));
    }
    return bytes;
}

uint256_t mod_add_N(const uint256_t& a, const uint256_t& b) {
    uint256_t res;
    uint64_t carry = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t sum = a.limbs[i] + b.limbs[i] + carry;
        carry = (sum < a.limbs[i]) || (carry && sum == a.limbs[i]);
        res.limbs[i] = sum;
    }
    bool ge = true;
    for (int i = 3; i >= 0; i--) {
        if (res.limbs[i] > N.limbs[i]) break;
        if (res.limbs[i] < N.limbs[i]) { ge = false; break; }
    }
    if (ge) {
        uint64_t borrow = 0;
        for (int i = 0; i < 4; i++) {
            uint64_t diff = res.limbs[i] - N.limbs[i] - borrow;
            borrow = (res.limbs[i] < N.limbs[i]) || (borrow && res.limbs[i] == N.limbs[i]);
            res.limbs[i] = diff;
        }
    }
    return res;
}

uint256_t mod_neg_N(const uint256_t& a) {
    if ((a.limbs[0] | a.limbs[1] | a.limbs[2] | a.limbs[3]) == 0) return a;
    uint256_t res;
    uint64_t borrow = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t diff = N.limbs[i] - a.limbs[i] - borrow;
        borrow = (N.limbs[i] < a.limbs[i]) || (borrow && N.limbs[i] == a.limbs[i]);
        res.limbs[i] = diff;
    }
    return res;
}

uint256_t mod_sub_N(const uint256_t& a, const uint256_t& b) {
    return mod_add_N(a, mod_neg_N(b));
}

void getfcw(int key_range) {
    int    w        = 4;
    double exp_steps = std::pow(2, key_range / 2.0);
    size_t l2Size   = 0;
    size_t l3Size   = 0;
    for (int idx = 0;; idx++) {
        std::ifstream levelFile("/sys/devices/system/cpu/cpu0/cache/index"
                                + std::to_string(idx) + "/level");
        if (!levelFile.is_open()) break;
        int L; levelFile >> L;

        std::ifstream typeFile("/sys/devices/system/cpu/cpu0/cache/index"
                               + std::to_string(idx) + "/type");
        std::string type; typeFile >> type;
        if (type != "Data" && type != "Unified") continue;

        std::ifstream sizeFile("/sys/devices/system/cpu/cpu0/cache/index"
                               + std::to_string(idx) + "/size");
        std::string sizeStr; sizeFile >> sizeStr;
        if (sizeStr.empty()) continue;

        size_t mult = 1;
        if      (sizeStr.back() == 'K') mult = 1024ULL;
        else if (sizeStr.back() == 'M') mult = 1024ULL * 1024ULL;

        try {
            size_t size = std::stoul(sizeStr.substr(0, sizeStr.size() - 1)) * mult;
            if (exp_steps < size) { if (L == 3) l3Size = size; }
            else                  { if (L == 2) l2Size = size; }
        }
        catch (const std::invalid_argument& e) {
            std::cout << ORANGE << "WRNG: " << e.what() << RESET << std::endl; continue;
        }
        catch (const std::out_of_range& e) {
            std::cout << ORANGE << "WRNG: " << e.what() << RESET << std::endl; continue;
        }
    }
    size_t lSize = (l2Size > 0) ? l2Size : l3Size;
    if (lSize > 0) {
        size_t maxPoints = lSize / 128;
        if (maxPoints > 0)
            w = static_cast<int>(std::floor(std::log2(static_cast<double>(maxPoints))));
    }
    if (w > 4) windowSize = w;
}

void initScalarSteps(uint64_t* steps, int ws) {
    int tableSize = (1 << ws) - 1;
    for (int i = 1; i <= tableSize; i++) {
        uint256_t val = { static_cast<uint64_t>(i), 0, 0, 0 };
        int idx = i - 1;
        for (int k = 0; k < 4; k++) steps[idx * 4 + k] = val.limbs[k];
    }
}

void init_secp256k1(int key_range) {
    getfcw(key_range);
    preCompG    = new ECPointJacobian[1ULL << windowSize];
    preCompGphi = new ECPointJacobian[1ULL << windowSize];
    preCompH    = new ECPointJacobian[1ULL << windowSize];
    preCompHphi = new ECPointJacobian[1ULL << windowSize];
    jacNorm     = new ECPointJacobian[windowSize];
    jacNormH    = new ECPointJacobian[windowSize];
    jacEndo     = new ECPointJacobian[windowSize];
    jacEndoH    = new ECPointJacobian[windowSize];
    initPreCompG(windowSize);
}

uint256_t add_uint256(const uint256_t& a, const uint256_t& b) {
    uint256_t result{};
    uint64_t carry = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t sum = a.limbs[i] + b.limbs[i] + carry;
        carry = carry ? (sum <= a.limbs[i]) : (sum < a.limbs[i]);
        result.limbs[i] = sum;
    }
    return result;
}

uint256_t sub_uint256(const uint256_t& a, const uint256_t& b) {
    uint256_t result{};
    uint64_t borrow = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t ai  = a.limbs[i];
        uint64_t bi  = b.limbs[i];
        uint64_t res = ai - bi - borrow;
        borrow = borrow ? (ai <= bi) : (ai < bi);
        result.limbs[i] = res;
    }
    return result;
}

int compare_uint256(const uint256_t& a, const uint256_t& b) {
    for (int i = 3; i >= 0; i--) {
        if (a.limbs[i] > b.limbs[i]) return  1;
        if (a.limbs[i] < b.limbs[i]) return -1;
    }
    return 0;
}

uint256_t rng_mersenne_twister(const uint256_t& min_scalar,
                               const uint256_t& max_scalar,
                               int key_range,
                               std::mt19937_64& rng) {
    uint256_t r{};
    uint256_t range = add_uint256(sub_uint256(max_scalar, min_scalar), {1, 0, 0, 0});
    int max_limb_idx      = (key_range - 1) / 64;
    int bits_in_last_limb =  key_range      % 64;
    do {
        for (int i = 0; i < 4; i++) r.limbs[i] = rng();
        for (int i = max_limb_idx + 1; i < 4; i++) r.limbs[i] = 0;
        if (bits_in_last_limb > 0)
            r.limbs[max_limb_idx] &= (1ULL << bits_in_last_limb) - 1;
    } while (compare_uint256(r, range) >= 0);
    return add_uint256(r, min_scalar);
}

uint32_t get_step_idx(const uint64_t* x, uint32_t N_STEPS) {
    uint64_t combined = x[0] ^ (x[1] << 1) ^ (x[2] << 2) ^ (x[3] << 3);
    MurmurHash3 hasher;
    return static_cast<uint32_t>(hasher(combined) % N_STEPS);
}

bool DP(const uint64_t* affine_x, int DP_BITS) {
    return (affine_x[0] & ((1ULL << DP_BITS) - 1)) == 0;
}

void batchJacobianToAffine(ECPointAffine*        aff_out,
                            const ECPointJacobian* jac_in,
                            int                    count,
                            uint64_t*              scratch_prefix,
                            uint64_t*              scratch_inv) {
    if (count <= 0) return;

    if (jacobianIsInfinity(&jac_in[0]))
        memcpy(&scratch_prefix[0], ONE_MONT, 32);
    else
        memcpy(&scratch_prefix[0], jac_in[0].Z, 32);

    for (int i = 1; i < count; i++) {
        if (jacobianIsInfinity(&jac_in[i]))
            memcpy(&scratch_prefix[i * 4], &scratch_prefix[(i - 1) * 4], 32);
        else
            modMulMontP(&scratch_prefix[i * 4], &scratch_prefix[(i - 1) * 4], jac_in[i].Z);
    }

    uint64_t total_inv[4];
    modExpMontP(total_inv, &scratch_prefix[(count - 1) * 4], SUB2_FP);

    uint64_t current_inv[4];
    memcpy(current_inv, total_inv, 32);

    for (int i = count - 1; i > 0; i--) {
        if (jacobianIsInfinity(&jac_in[i])) continue;
        modMulMontP(&scratch_inv[i * 4], current_inv, &scratch_prefix[(i - 1) * 4]);
        modMulMontP(current_inv, current_inv, jac_in[i].Z);
    }
    if (!jacobianIsInfinity(&jac_in[0]))
        memcpy(&scratch_inv[0], current_inv, 32);

    for (int i = 0; i < count; i++) {
        if (jacobianIsInfinity(&jac_in[i])) {
            aff_out[i].infinity = 1;
            memset(aff_out[i].x, 0, 32);
            memset(aff_out[i].y, 0, 32);
            continue;
        }
        // FIX 1: removido z3 não-utilizado
        uint64_t* z_inv = &scratch_inv[i * 4];
        uint64_t z2[4], tmp_mont[4];
        modMulMontP(z2,       z_inv,       z_inv);
        modMulMontP(tmp_mont, jac_in[i].X, z2);
        fromMontgomeryP(aff_out[i].x, tmp_mont);
        aff_out[i].infinity = 0;
    }
}

uint256_t prho(const std::string& target_pubkey_hex,
               int key_range,
               int WALKERS,
               int DP_BITS) {

    std::atomic<bool>              search_in_progress(true);
    std::atomic<unsigned long long> total_iters{0};
    std::atomic<unsigned long long> total_cycles{0};

    // ── Registra signal handler ───────────────────────────────────────────────
    // FIX 3/4: handler só seta flag; a lógica de salvar fica no loop principal
    g_signal_received = 0;
    struct sigaction sa{};
    sa.sa_handler = signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    auto start_time   = std::chrono::system_clock::now();
    auto start_time_t = std::chrono::system_clock::to_time_t(start_time);
    std::tm start_tm{};
    localtime_r(&start_time_t, &start_tm);

    uint256_t k{};
    uint256_t min_scalar{}, max_scalar{};
    {
        int limb = (key_range - 1) / 64;
        int bit  = (key_range - 1) % 64;
        min_scalar.limbs[limb] = 1ULL << bit;
        for (int i = 0; i < limb; i++) max_scalar.limbs[i] = ~0ULL;
        max_scalar.limbs[limb] = (bit == 63) ? ~0ULL : (1ULL << (bit + 1)) - 1;
    }

    std::cout << CYAN << "Started at: " << RESET << PINK << std::put_time(&start_tm, "%H:%M:%S") << RESET << "\n";
    std::cout << CYAN << "WALKERS: "    << RESET << PINK << WALKERS   << RESET << "\n";
    std::cout << CYAN << "DP BITS: "    << RESET << PINK << DP_BITS   << RESET << "\n";
    std::cout << CYAN << "Key Range: "  << RESET << PINK << key_range << RESET << "\n";
    std::cout << CYAN << "Min Range: "  << RESET << gradient_zeros(uint256_to_hex(min_scalar), DARK_PINK, PINK) << "\n";
    std::cout << CYAN << "Max Range: "  << RESET << gradient_zeros(uint256_to_hex(max_scalar), DARK_PINK, PINK) << "\n";
    std::cout << BLUE << "---------------------------------------------------------------------------" << RESET << "\n\n\n\n";

    auto target_pubkey = hex_to_bytes(target_pubkey_hex);
    ECPointAffine   target_affine{};
    ECPointJacobian target_affine_jac{};
    decompressPublicKey(&target_affine, target_pubkey.data());
    affineToJacobian(&target_affine_jac, &target_affine);
    initPreCompH(&target_affine_jac, windowSize);

    ECPointJacobian G_OFFSET;
    jacobianScalarMultPhi(&G_OFFSET, preCompG, preCompGphi, max_scalar.limbs, windowSize);
    if (!jacobianIsInfinity(&G_OFFSET)) modSubP(G_OFFSET.Y, ZERO, G_OFFSET.Y);

    const uint32_t N_STEPS = 2048;
    struct StepLocal { ECPointJacobian point; uint256_t a; uint256_t b; };
    std::vector<StepLocal> localStepTable(N_STEPS);
    std::mt19937_64 salt(target_affine.x[0]);

    uint256_t stepSize{};
    stepSize.limbs[(key_range / 2) / 64] = 1ULL << ((key_range / 2) % 64);

    for (int i = 0; i < static_cast<int>(N_STEPS); i++) {
        localStepTable[i].a = rng_mersenne_twister({}, stepSize, key_range / 2, salt);
        localStepTable[i].b = {};
        uint64_t a_tmp[4];
        uint256_to_uint64_array(a_tmp, localStepTable[i].a);
        jacobianScalarMultPhi(&localStepTable[i].point, preCompG, preCompGphi, a_tmp, windowSize);
        ECPointAffine aff_step;
        jacobianToAffine(&aff_step, &localStepTable[i].point);
        affineToJacobian(&localStepTable[i].point, &aff_step);
    }

    // ── dp_table com checkpoint ───────────────────────────────────────────────
    DPTable dp_table;

    uint64_t loaded_dps = load_dp_table(dp_table, g_checkpoint_file);
    if (loaded_dps > 0) {
        std::cout << ORANGE << "[CHECKPOINT] " << RESET << GREEN
                  << loaded_dps << " Distinguished Points carregados de: "
                  << g_checkpoint_file << RESET << std::endl;
    } else {
        std::cout << ORANGE << "[CHECKPOINT] " << RESET
                  << "Nenhum checkpoint encontrado. Iniciando do zero." << std::endl;
    }

    std::vector<WalkState> walkers_state(WALKERS);
    std::vector<uint64_t>  sharedScalarStepsG((1ULL << windowSize) * 4);
    std::vector<uint64_t>  sharedScalarStepsH((1ULL << windowSize) * 4);
    initScalarSteps(sharedScalarStepsG.data(), windowSize);
    initScalarSteps(sharedScalarStepsH.data(), windowSize);

    std::string header = "\033[96m[!] Loading Walkers... \033[0m";
    for (int i = 0; i < WALKERS; i++) {
        walkers_state[i].rng.seed(std::random_device{}() ^ static_cast<uint64_t>(i));
        walkers_state[i].buffers = new Buffers();
        walkers_state[i].buffers->scalarStepsG = sharedScalarStepsG.data();
        walkers_state[i].buffers->scalarStepsH = sharedScalarStepsH.data();
        walkers_state[i].a = rng_mersenne_twister(min_scalar, max_scalar, key_range, walkers_state[i].rng);
        walkers_state[i].b = {};
        if (i % 2 != 0) walkers_state[i].b.limbs[0] = 1;
        walkers_state[i].walk_id       = static_cast<uint32_t>(i);
        walkers_state[i].snapshot_steps = 0;
        memset(walkers_state[i].snapshot_x, 0, 32);
        memset(walkers_state[i].prev_x1,    0, 32);
        memset(walkers_state[i].prev_x2,    0, 32);

        uint64_t a_arr[4];
        uint256_to_uint64_array(a_arr, walkers_state[i].a);
        ECPointJacobian Ra;
        jacobianScalarMultPhi(&Ra, preCompG, preCompGphi, a_arr, windowSize);
        if (i % 2 == 0) walkers_state[i].R = Ra;
        else pointAddJacobian(&walkers_state[i].R, &Ra, &target_affine_jac);

        if (i % 32 == 0 || i == WALKERS - 1)
            loading_bar(static_cast<uint64_t>(i + 1), static_cast<uint64_t>(WALKERS), header);
    }

    auto last_print = std::chrono::steady_clock::now();

    auto worker = [&](int id_start, int id_end) {
        try {
            int local_count = id_end - id_start;
            std::vector<ECPointJacobian> jac_batch(local_count);
            std::vector<ECPointAffine>   aff_batch(local_count);
            std::vector<uint64_t> scratch_prefix(local_count * 4);
            std::vector<uint64_t> scratch_inv   (local_count * 4);

            for (int i = 0; i < local_count; i++)
                jac_batch[i] = walkers_state[id_start + i].R;

            batchJacobianToAffine(aff_batch.data(), jac_batch.data(), local_count,
                                  scratch_prefix.data(), scratch_inv.data());

            while (search_in_progress.load(std::memory_order_acquire)) {

                // FIX 3/4: checa flag do signal handler aqui, para as threads
                if (g_signal_received) {
                    search_in_progress.store(false, std::memory_order_release);
                    break;
                }

                total_iters.fetch_add(local_count, std::memory_order_relaxed);

                for (int i = 0; i < local_count; i++) {
                    WalkState* w = &walkers_state[id_start + i];
                    memcpy(w->prev_x2, w->prev_x1,    32);
                    memcpy(w->prev_x1, aff_batch[i].x, 32);

                    uint32_t step_idx = get_step_idx(aff_batch[i].x, N_STEPS);
                    pointAddJacobian(&w->R, &w->R, &localStepTable[step_idx].point);
                    scalarAdd(w->a.limbs, w->a.limbs, localStepTable[step_idx].a.limbs);
                    if (compare_uint256(w->a, max_scalar) >= 0) {
                        w->a = mod_sub_N(w->a, max_scalar);
                        pointAddJacobian(&w->R, &w->R, &G_OFFSET);
                    }
                    jac_batch[i] = w->R;
                }

                batchJacobianToAffine(aff_batch.data(), jac_batch.data(), local_count,
                                      scratch_prefix.data(), scratch_inv.data());

                for (int i = 0; i < local_count; i++) {
                    WalkState* w = &walkers_state[id_start + i];

                    if (memcmp(aff_batch[i].x, w->snapshot_x, 32) == 0 ||
                        memcmp(aff_batch[i].x, w->prev_x1,    32) == 0 ||
                        memcmp(aff_batch[i].x, w->prev_x2,    32) == 0) {
                        MurmurHash3 hasher;
                        uint32_t idx = static_cast<uint32_t>(
                            hasher(aff_batch[i].x[0] ^ 0xABCDEFULL) % N_STEPS);
                        pointAddJacobian(&w->R, &w->R, &localStepTable[idx].point);
                        scalarAdd(w->a.limbs, w->a.limbs, localStepTable[idx].a.limbs);
                        if (compare_uint256(w->a, max_scalar) >= 0) {
                            w->a = mod_sub_N(w->a, max_scalar);
                            pointAddJacobian(&w->R, &w->R, &G_OFFSET);
                        }
                        ECPointAffine aff_jump;
                        jacobianToAffine(&aff_jump, &w->R);
                        aff_batch[i] = aff_jump;
                        w->snapshot_steps = 0;
                        memset(w->snapshot_x, 0xFF, 32);
                        memset(w->prev_x1,    0xFE, 32);
                        memset(w->prev_x2,    0xFD, 32);
                        total_cycles.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }

                    w->snapshot_steps++;
                    if ((w->snapshot_steps & (w->snapshot_steps - 1)) == 0)
                        memcpy(w->snapshot_x, aff_batch[i].x, 32);

                    if (!DP(aff_batch[i].x, DP_BITS)) continue;
                    w->snapshot_steps = 0;

                    try {
                        DPEntry found_dp;
                        bool    cl = false;

                        dp_table.lazy_emplace_l(
                            aff_batch[i].x[0],
                            [&](auto& bucket) {
                                for (const auto& entry : bucket.second) {
                                    if (entry.x == aff_batch[i].x[1]) {
                                        bool same = (compare_uint256(w->a, entry.a) == 0) &&
                                                    (compare_uint256(w->b, entry.b) == 0);
                                        if (!same) { found_dp = entry; cl = true; }
                                        return;
                                    }
                                }
                                if (!cl) {
                                    bucket.second.push_back({w->a, w->b, aff_batch[i].x[1]});
                                }
                            },
                            [&](auto bucket) {
                                bucket(aff_batch[i].x[0],
                                       std::vector<DPEntry>{{w->a, w->b, aff_batch[i].x[1]}});
                            }
                        );

                        if (cl) {
                            uint256_t da = (compare_uint256(w->a, found_dp.a) >= 0)
                                ? sub_uint256(w->a, found_dp.a)
                                : sub_uint256(N, sub_uint256(found_dp.a, w->a));

                            uint256_t db = (compare_uint256(found_dp.b, w->b) >= 0)
                                ? sub_uint256(found_dp.b, w->b)
                                : sub_uint256(N, sub_uint256(w->b, found_dp.b));

                            if (!scalarIsZero(db.limbs)) {
                                uint256_t inv_db = almostinverse(db, N);
                                uint64_t res_k[4];
                                scalarMul(res_k, da.limbs, inv_db.limbs);

                                unsigned char test_pub[33];
                                generatePublicKey(preCompG, preCompGphi, test_pub, res_k, windowSize);
                                if (memcmp(test_pub, target_pubkey.data(), 33) == 0) {
                                    memcpy(k.limbs, res_k, 32);
                                    search_in_progress.store(false, std::memory_order_release);
                                    break;
                                }
                            }
                        }
                    } catch (const std::exception& e) {
                        std::cerr << RED << "\n[Thread Error]: " << e.what() << RESET << std::endl;
                        search_in_progress.store(false);
                        return;
                    }
                }
            }
        } catch (const std::exception& e) {
            std::cerr << RED << "\n[Thread Error]: " << e.what() << RESET << std::endl;
            search_in_progress.store(false);
        } catch (...) {
            std::cerr << RED << "\n[Thread Error]: unknown" << RESET << std::endl;
            search_in_progress.store(false);
        }
    };

    std::thread progress_thread([&]() {
        const long double M = ldexpl(1.0L, key_range);
        while (search_in_progress.load(std::memory_order_acquire)) {
            auto now = std::chrono::steady_clock::now();
            if (now - last_print >= std::chrono::seconds(10)) {
                long double ki   = static_cast<long double>(total_iters.load(std::memory_order_relaxed));
                long double x    = std::log2l((ki * ki) / (2.0L * M));
                long double d    = (x <= 1.0L) ? 0.0L : x;
                long double prob = (1.0L - expl(-d)) * 100.0L;
                std::string health = (total_cycles.load() == 0)
                    ? " - \033[91mGood\033[0m"
                    : " - \033[92mBad\033[0m";
                std::cout
                    << CYAN << "\033[3A\r"
                    << "\033[2KTotal Ops/10s: "         << RESET << GREEN << total_iters.load()   << RESET << "\n"
                    << CYAN << "\033[2KSelf-Collision Cycles: " << RESET << GREEN << total_cycles.load() << health  << RESET << "\n"
                    << CYAN << "\033[2KCollision Probability: " << RESET << GREEN
                    << std::fixed << std::setprecision(8) << static_cast<double>(prob) << "...%\n"
                    << RESET << std::flush;
                last_print = now;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    });

    if (WALKERS == 0) {
        search_in_progress.store(false, std::memory_order_release);
        if (progress_thread.joinable()) progress_thread.join();
        return k;
    }

    if (cores == 0) cores = 2;
    cores = std::min<unsigned int>(cores, static_cast<unsigned int>(WALKERS));
    int chunk = WALKERS / static_cast<int>(cores);

    std::vector<std::thread> threads;
    threads.reserve(cores);
    for (unsigned int t = 0; t < cores; t++) {
        int start = static_cast<int>(t) * chunk;
        int end   = (t == cores - 1) ? WALKERS : start + chunk;
        threads.emplace_back(worker, start, end);
    }
    for (auto& th : threads) { if (th.joinable()) th.join(); }

    search_in_progress.store(false, std::memory_order_release);
    if (progress_thread.joinable()) progress_thread.join();

    // ── FIX 4: salva apenas uma vez, aqui, depois que todas as threads pararam
    // Verifica se foi interrompido por sinal OU terminou sem encontrar a chave
    bool key_found = false;
    for (int i = 0; i < 4; i++) { if (k.limbs[i] != 0) { key_found = true; break; } }

    if (!key_found) {
        std::cout << "\n" << ORANGE << "[CHECKPOINT] Salvando progresso..." << RESET << std::endl;
        save_dp_table(dp_table, g_checkpoint_file);
    }

    for (auto& w : walkers_state) {
        if (w.buffers) { delete w.buffers; w.buffers = nullptr; }
    }
    dp_table.clear();

    auto end_time = std::chrono::system_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::seconds>(end_time - start_time);
    std::cout << "\n";
    std::cout << CYAN << "Total duration: " << RESET << PINK
              << std::setw(2) << std::setfill('0') << duration.count() / 3600 << ":"
              << std::setw(2) << std::setfill('0') << (duration.count() % 3600) / 60 << ":"
              << std::setw(2) << std::setfill('0') << duration.count() % 60
              << RESET << "\n";
    return k;
}

void save_key(const std::string& pub_key_hex, const uint256_t& priv_key) {
    std::ofstream outfile("DISCRETE_LOGS_SOLVED", std::ios::app);
    if (outfile.is_open()) {
        outfile << pub_key_hex << " : " << uint256_to_hex(priv_key) << "\n";
        outfile.close();
        std::cout << ORANGE << "[INFO!] " << RESET
                  << "Key successfully saved in " << BLUE << "DISCRETE_LOGS_SOLVED" << RESET << std::endl;
    } else {
        std::cerr << RED << "[ERROR!] We were unable to open the file to save the key!" << RESET << std::endl;
    }
}

std::string EncodeBase58(const std::vector<unsigned char>& data) {
    std::vector<int> digits;
    for (unsigned char byte : data) {
        int carry = byte;
        for (size_t j = 0; j < digits.size(); ++j) {
            carry    += digits[j] * 256;
            digits[j] = carry % 58;
            carry    /= 58;
        }
        while (carry > 0) { digits.push_back(carry % 58); carry /= 58; }
    }
    std::string result;
    for (unsigned char byte : data) { if (byte == 0) result += '1'; else break; }
    for (auto it = digits.rbegin(); it != digits.rend(); ++it) result += BASE_58[*it];
    return result;
}

std::vector<unsigned char> DoubleSHA256(const std::vector<unsigned char>& data) {
    std::vector<unsigned char> hash1(SHA256_DIGEST_LENGTH);
    std::vector<unsigned char> hash2(SHA256_DIGEST_LENGTH);
    SHA256(data.data(), data.size(), hash1.data());
    SHA256(hash1.data(), hash1.size(), hash2.data());
    return hash2;
}

std::string EncodeBase58Check(const std::vector<unsigned char>& payload) {
    std::vector<unsigned char> hash = DoubleSHA256(payload);
    std::vector<unsigned char> data = payload;
    data.insert(data.end(), hash.begin(), hash.begin() + 4);
    return EncodeBase58(data);
}

std::string HexToWif(const std::string& hexKey) {
    std::vector<unsigned char> keyBytes = hex_to_bytes(hexKey);
    std::vector<unsigned char> payload;
    payload.push_back(0x80);
    payload.insert(payload.end(), keyBytes.begin(), keyBytes.end());
    payload.push_back(0x01);
    return EncodeBase58Check(payload);
}

int main(int argc, char* argv[]) {
    std::string pub_key_hex;
    int key_range = 0;
    int walkers   = 0;
    int dp        = -1;

    if (argc == 1) {
        std::cout << "The Parameters Cannot Be Empty!" << std::endl;
        return 1;
    }

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if      (arg == "--pubkey"   && i + 1 < argc) pub_key_hex = argv[++i];
        else if (arg == "--keyrange" && i + 1 < argc) key_range   = std::stoi(argv[++i]);
        else if (arg == "--walkers"  && i + 1 < argc) walkers     = std::stoi(argv[++i]);
        else if (arg == "--dp"       && i + 1 < argc) dp          = std::stoi(argv[++i]);
        else {
            std::cout << BLUE << "---------------------------------------------------------------------------" << RESET << "\n";
            std::cerr << ORANGE << "[USAGE]: " << RESET << GREEN << argv[0] << RESET << " --? <?> --? <?> --? <?>\n"
                      << GREEN << "* " << RESET << "--pubkey   => Compressed Public Key <hex>      (" << RED   << "*" << RESET << "Required)\n"
                      << GREEN << "* " << RESET << "--keyrange => Key Range Bits <int>              (" << RED   << "*" << RESET << "Required)\n"
                      << GREEN << "* " << RESET << "--walkers  => Number Of Walkers <int>           (" << RED   << "*" << RESET << "Required)\n"
                      << GREEN << "* " << RESET << "--dp       => Distinguished Points Bits <int>   (" << GREEN << "*" << RESET << "Optional)\n";
            std::cout << BLUE << "---------------------------------------------------------------------------" << RESET << "\n";
            return 1;
        }
    }

    if (pub_key_hex.length() != 66) {
        std::cerr << RED << "[ERROR] Compressed Public Key must be exactly 66 characters (02/03 + 64 hex)." << RESET << std::endl;
        return 1;
    }
    std::string prefix = pub_key_hex.substr(0, 2);
    if (prefix != "02" && prefix != "03") {
        std::cerr << RED << "[ERROR] Unusual prefix: " << prefix << ", expected 02 or 03." << RESET << std::endl;
        return 1;
    }
    if (key_range < 1 || key_range > 256) {
        std::cerr << RED << "[ERROR] Key Range outside permitted limits (1-256)." << RESET << std::endl;
        return 1;
    }

    // ── Nome do checkpoint baseado na pubkey + keyrange ───────────────────────
    g_checkpoint_file = "checkpoint_" + pub_key_hex.substr(2, 8)
                      + "_kr" + std::to_string(key_range) + ".bin";

    std::cout << BLUE << "---------------------------------------------------------------------------" << RESET << "\n";

    if (dp <= 0) {
        dp = std::abs(static_cast<int>(std::round(key_range / 2.0 - 10.0)));
        std::cout << ORANGE << "[INFO] " << RESET << GREEN << "DP set automatically to " << dp << RESET << "\n";
    }

    std::cout << ORANGE << "[INFO] " << RESET << GREEN
              << "Checkpoint file: " << RESET << CYAN << g_checkpoint_file << RESET << "\n";
    std::cout << ORANGE << "[INFO] " << RESET << GREEN
              << "Press Ctrl+C to save and quit\n" << RESET;
    std::cout << ORANGE << "[INFO] " << RESET << GREEN
              << "Auto Window-Size for secp256k1: " << RESET << PINK << windowSize << RESET << "\n";

    if (walkers != static_cast<int>(cores * 512)) {
        std::cout << ORANGE << "[WRNG] For its " << PINK << cores << RESET
                  << ORANGE << " Cores, The Ideal Number Of Walkers Is: " << RESET
                  << PINK << (cores * 512) << RESET << ".\n";
    }
    std::cout << BLUE << "---------------------------------------------------------------------------" << RESET << "\n";

    init_secp256k1(key_range);
    uint256_t found_key = prho(pub_key_hex, key_range, walkers, dp);

    bool key_found = false;
    for (int i = 0; i < 4; i++) { if (found_key.limbs[i] != 0) { key_found = true; break; } }

    if (!key_found) {
        std::cout << ORANGE << "[INFO] " << RESET
                  << "Search ended without finding the key. Checkpoint saved." << std::endl;
    } else {
        // Apaga o checkpoint ao encontrar a chave
        std::remove(g_checkpoint_file.c_str());

        std::cout << GREEN << "[SUCCESS!] " << RESET << "Collision Found!" << std::endl;

        unsigned char test_pub[33];
        auto target_pubkey = hex_to_bytes(pub_key_hex);
        generatePublicKey(preCompG, preCompGphi, test_pub, found_key.limbs, windowSize);

        if (memcmp(test_pub, target_pubkey.data(), 33) != 0) {
            std::cout << RED << "[ERROR!] Incorrect Public Key: " << RESET;
            for (int i = 0; i < 33; i++) printf("%02x", test_pub[i]);
            std::cout << std::dec << "\n";
        } else {
            std::cout << GREEN << "[SUCCESS!] " << RESET << "Public Key Match: " << PINK;
            for (int i = 0; i < 33; i++) printf("%02x", test_pub[i]);
            std::cout << RESET << std::dec << "\n";
        }

        save_key(pub_key_hex, found_key);
        std::cout << ORANGE << "[WIF Key]: "     << CYAN  << HexToWif(uint256_to_hex(found_key)) << RESET << "\n";
        std::cout << GREEN  << "[Private Key]: " << RESET << gradient_zeros(uint256_to_hex(found_key), DARK_PINK, PINK) << "\n";

        double key_val = 0.0;
        for (int i = 0; i < 4; i++)
            key_val += static_cast<double>(found_key.limbs[i]) * std::pow(2.0, i * 64);
        double range_start  = std::pow(2.0, key_range - 1);
        double range_end    = std::pow(2.0, key_range);
        double relative_pos = (key_val - range_start) / (range_end - range_start);
        std::cout << CYAN << "[% Of The Range]: " << RESET << PINK
                  << std::fixed << std::setprecision(2) << (relative_pos * 100.0)
                  << "%" << RESET << "\n";
    }

    delete[] preCompG;    delete[] preCompGphi;
    delete[] preCompH;    delete[] preCompHphi;
    delete[] jacNorm;     delete[] jacNormH;
    delete[] jacEndo;     delete[] jacEndoH;

    return 0;
}
