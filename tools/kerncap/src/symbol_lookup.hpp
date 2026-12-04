#pragma once

#include <string>
#include <vector>

namespace kerncap {

// Strip the HSA kernel-descriptor suffix so HIP/HSA lookups share one name.
inline std::string strip_kd_suffix(std::string name) {
    if (name.size() > 3 && name.compare(name.size() - 3, 3, ".kd") == 0) {
        name.resize(name.size() - 3);
    }
    return name;
}

// Triton often exports the compiled kernel as ``_foo_impl`` while kerncap
// capture records the Python ``@triton.jit`` name ``foo``. AVO Source
// wrappers do the same. Replay must accept either spelling.
inline std::vector<std::string> symbol_lookup_names(const std::string& symbol) {
    const std::string bare = strip_kd_suffix(symbol);
    std::vector<std::string> names;
    auto add = [&](const std::string& name) {
        if (name.empty()) {
            return;
        }
        for (const auto& existing : names) {
            if (existing == name) {
                return;
            }
        }
        names.push_back(name);
    };
    add(bare);
    add(bare + ".kd");
    constexpr const char* kImpl = "_impl";
    const auto impl_len = std::char_traits<char>::length(kImpl);
    if (bare.size() > impl_len &&
        bare.compare(bare.size() - impl_len, impl_len, kImpl) == 0) {
        std::string user = bare.substr(0, bare.size() - impl_len);
        if (!user.empty() && user.front() == '_') {
            user.erase(0, 1);
        }
        add(user);
        add(user + ".kd");
        add(std::string("_") + user + "_impl");
        add(std::string("_") + user + "_impl.kd");
    } else {
        add(std::string("_") + bare + "_impl");
        add(std::string("_") + bare + "_impl.kd");
    }
    return names;
}

inline bool symbols_related(const std::string& left, const std::string& right) {
    const std::string a = strip_kd_suffix(left);
    const std::string b = strip_kd_suffix(right);
    if (a.empty() || b.empty()) {
        return false;
    }
    if (a == b) {
        return true;
    }
    auto aliases_match = [](const std::string& symbol, const std::string& other) {
        const std::string bare = strip_kd_suffix(other);
        for (const auto& name : symbol_lookup_names(symbol)) {
            if (strip_kd_suffix(name) == bare) {
                return true;
            }
        }
        return false;
    };
    return aliases_match(left, right) || aliases_match(right, left);
}

inline bool is_hip_kernel_name(const std::string& name) {
    return !name.empty() &&
           !(name.size() > 3 && name.compare(name.size() - 3, 3, ".kd") == 0);
}

}  // namespace kerncap
